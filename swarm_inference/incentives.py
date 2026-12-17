"""Continuity-aligned incentives and Sybil resistance for untrusted peers.

This is a *local economic ledger* reference model. It keeps balances in
memory and is not a blockchain, token, or settlement system. Its rules are
explicit and auditable, and it is meant to be tested and reasoned about, not
treated as production money.

What the ledger enforces:

* Sybil cost floor: a provider must stake at least ``min_stake`` to register.
* Web-of-trust vouching: a voucher must be active and unjailed. A verified
  fraud on a vouched provider also penalizes the voucher, so vouching for a
  cheater has a cost.
* Idempotent token credit: a closure certificate pays at most once per
  ``(session_id, epoch, closure_cert)``.
* Standby protection pays only when the caller asserts ``was_qualified``.
  Connectivity alone earns nothing (the "serving again != protected again"
  principle). The ledger trusts this flag; it is computed upstream by
  ``qualification.check_qualification``.
* Slashing requires a fraud proof that the injected ``fraud_verifier`` accepts.
  The ledger never slashes on unverified claims, and each batch is slashed at
  most once.

What is a model, not a proof:

* ``sybil_attack_analysis`` is an expected-value calculation under a simple
  model: audits hit each batch independently with probability ``audit_rate``
  and a caught cheater loses ``slash_fraction * stake_per_node``. Real audit
  coverage, collusion, and correlated failures are not modeled.
* Closure certificates are treated as opaque strings. Verifying them is the
  job of the caller.

This module uses only the Python standard library.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from .verify import FraudProof

__all__ = [
    "ProviderAccount",
    "IncentiveLedger",
]

DEFAULT_MIN_STAKE = 10.0
DEFAULT_TOKEN_RATE = 0.001
DEFAULT_STANDBY_RATE = 0.0001
DEFAULT_CHALLENGER_SHARE = 0.5


@dataclass
class ProviderAccount:
    """Mutable account state for one provider."""

    provider_id: str
    stake: float
    balance: float = 0.0
    earned_decode: float = 0.0
    earned_standby: float = 0.0
    slashed_total: float = 0.0
    jailed: bool = False
    vouched_by: str | None = None
    vouch_weight: float = 0.0


def _require_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")


def _require_fraction(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


@dataclass
class IncentiveLedger:
    """In-memory economic ledger for providers, challengers, and vouchers.

    Args:
        min_stake: Minimum stake to register, and the threshold below which a
            provider is jailed after slashing.
        token_rate: Payout per committed token.
        standby_rate: Payout per qualified standby second.
        challenger_share: Fraction of each slash paid to the challenger. The
            rest is burned.
        fraud_verifier: Callable returning True only for a verified fraud proof.
            Without it, slashing is refused.
    """

    min_stake: float = DEFAULT_MIN_STAKE
    token_rate: float = DEFAULT_TOKEN_RATE
    standby_rate: float = DEFAULT_STANDBY_RATE
    challenger_share: float = DEFAULT_CHALLENGER_SHARE
    fraud_verifier: Callable[[FraudProof], bool] | None = None
    accounts: dict[str, ProviderAccount] = field(default_factory=dict)
    challenger_rewards: dict[str, float] = field(default_factory=dict)
    burned: float = 0.0
    _credited: set[tuple[str, int, str]] = field(default_factory=set)
    _slashed_batches: set[tuple[str, str, int]] = field(default_factory=set)

    def __post_init__(self) -> None:
        _require_non_negative("min_stake", self.min_stake)
        _require_non_negative("token_rate", self.token_rate)
        _require_non_negative("standby_rate", self.standby_rate)
        _require_fraction("challenger_share", self.challenger_share)

    def _account(self, provider_id: str) -> ProviderAccount:
        if provider_id not in self.accounts:
            raise KeyError(f"unknown provider {provider_id!r}")
        return self.accounts[provider_id]

    def register_provider(
        self,
        provider_id: str,
        *,
        stake: float,
        vouched_by: str | None = None,
    ) -> ProviderAccount:
        """Register a provider with a stake at or above ``min_stake``.

        If ``vouched_by`` is given, the voucher must be registered, active, and
        unjailed. The vouched stake is recorded as ``vouch_weight``.

        Raises:
            ValueError: On duplicate registration, under-staking, or an invalid voucher.
        """
        if provider_id in self.accounts:
            raise ValueError(f"provider {provider_id!r} already registered")
        _require_non_negative("stake", stake)
        if stake < self.min_stake:
            raise ValueError(f"stake {stake} is below min_stake {self.min_stake}")
        if vouched_by is not None:
            if vouched_by == provider_id:
                raise ValueError("a provider cannot vouch for itself")
            voucher = self.accounts.get(vouched_by)
            if voucher is None:
                raise ValueError(f"voucher {vouched_by!r} is not registered")
            if voucher.jailed:
                raise ValueError(f"voucher {vouched_by!r} is jailed")
        account = ProviderAccount(
            provider_id=provider_id,
            stake=float(stake),
            vouched_by=vouched_by,
            vouch_weight=float(stake) if vouched_by is not None else 0.0,
        )
        self.accounts[provider_id] = account
        return account

    def credit_committed_tokens(
        self,
        provider_id: str,
        *,
        session_id: str,
        epoch: int,
        token_count: int,
        closure_cert: str,
    ) -> float:
        """Pay for committed tokens, idempotently per closure certificate.

        Replaying the same ``(session_id, epoch, closure_cert)`` pays 0. Jailed
        providers earn nothing.

        Returns:
            The amount credited on this call.
        """
        account = self._account(provider_id)
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        if not closure_cert:
            raise ValueError("closure_cert must be non-empty")
        key = (session_id, int(epoch))
        if key in self._credited or account.jailed:
            return 0.0
        self._credited.add(key)
        amount = token_count * self.token_rate
        account.balance += amount
        account.earned_decode += amount
        return amount

    def credit_standby_protection(
        self,
        provider_id: str,
        *,
        session_id: str,
        qualified_seconds: float,
        was_qualified: bool,
    ) -> float:
        """Pay a standby protection bounty only when ``was_qualified`` is True.

        Connectivity alone, or unverified standby time, earns 0.

        Returns:
            The amount credited on this call.
        """
        account = self._account(provider_id)
        _require_non_negative("qualified_seconds", qualified_seconds)
        if not was_qualified or account.jailed:
            return 0.0
        amount = qualified_seconds * self.standby_rate
        account.balance += amount
        account.earned_standby += amount
        return amount

    def slash_provider(
        self,
        provider_id: str,
        fraud_proof: FraudProof,
        *,
        slash_fraction: float = 0.5,
        voucher_penalty_fraction: float = 0.1,
        challenger_id: str | None = None,
    ) -> dict:
        """Slash a provider on a verified fraud proof.

        The provider loses ``slash_fraction`` of its stake. The challenger gets
        ``challenger_share`` of the slashed amount, and the rest is burned. A
        vouched provider's voucher loses ``voucher_penalty_fraction`` of the
        slashed amount, capped at the voucher's stake. A provider left below
        ``min_stake`` is jailed. Each batch can be slashed at most once.

        Raises:
            ValueError: If no fraud verifier is configured, the proof is rejected
                or is for another provider, or the batch was already slashed.
        """
        account = self._account(provider_id)
        _require_fraction("slash_fraction", slash_fraction)
        _require_fraction("voucher_penalty_fraction", voucher_penalty_fraction)
        if self.fraud_verifier is None:
            raise ValueError("no fraud verifier configured; refusing to slash")
        if fraud_proof.provider_id != provider_id:
            raise ValueError("fraud proof names a different provider")
        if not self.fraud_verifier(fraud_proof):
            raise ValueError("fraud proof rejected by verifier")
        batch_key = (provider_id, fraud_proof.session_id, fraud_proof.batch_index)
        if batch_key in self._slashed_batches:
            raise ValueError("this batch has already been slashed")
        self._slashed_batches.add(batch_key)

        slashed = min(account.stake, slash_fraction * account.stake)
        account.stake -= slashed
        account.slashed_total += slashed

        bounty = slashed * self.challenger_share if challenger_id is not None else 0.0
        if challenger_id is not None:
            self.challenger_rewards[challenger_id] = (
                self.challenger_rewards.get(challenger_id, 0.0) + bounty
            )
        self.burned += slashed - bounty

        jailed_now = account.stake < self.min_stake
        if jailed_now:
            account.jailed = True

        voucher_id = account.vouched_by
        voucher_penalty = 0.0
        voucher_jailed = False
        if voucher_id is not None and voucher_id in self.accounts:
            voucher = self.accounts[voucher_id]
            voucher_penalty = min(voucher.stake, voucher_penalty_fraction * slashed)
            voucher.stake -= voucher_penalty
            voucher.slashed_total += voucher_penalty
            if voucher.stake < self.min_stake:
                voucher.jailed = True
                voucher_jailed = True
            self.burned += voucher_penalty

        return {
            "provider_id": provider_id,
            "slashed": slashed,
            "challenger_bounty": bounty,
            "burned": slashed - bounty,
            "remaining_stake": account.stake,
            "jailed": account.jailed,
            "voucher_id": voucher_id,
            "voucher_penalty": voucher_penalty,
            "voucher_jailed": voucher_jailed,
        }

    def sybil_attack_analysis(
        self,
        *,
        honest_stake: float,
        audit_rate: float,
        slash_fraction: float,
        cheat_gain_per_batch: float,
        stake_per_node: float,
    ) -> dict:
        """Expected-value analysis of cheating under the audit model.

        Per batch, a cheater gains ``cheat_gain_per_batch`` and, with probability
        ``audit_rate``, loses ``slash_fraction * stake_per_node``. So
        ``expected_profit = cheat_gain - audit_rate * slash_fraction * stake_per_node``.
        ``min_deterrent_stake`` is the smallest stake for which the expected
        profit is not positive, and ``incentive_compatible`` is True when the
        per-node stake meets it.

        Returns:
            A dict with the expected profit, the minimum deterrent stake, the
            margin, and the ``incentive_compatible`` flag. ``honest_stake`` is
            echoed for reporting.
        """
        _require_non_negative("honest_stake", honest_stake)
        _require_fraction("audit_rate", audit_rate)
        _require_fraction("slash_fraction", slash_fraction)
        _require_non_negative("cheat_gain_per_batch", cheat_gain_per_batch)
        _require_non_negative("stake_per_node", stake_per_node)

        detection = audit_rate * slash_fraction
        expected_loss = detection * stake_per_node
        expected_profit = cheat_gain_per_batch - expected_loss
        if detection > 0:
            min_deterrent = cheat_gain_per_batch / detection
        else:
            min_deterrent = math.inf if cheat_gain_per_batch > 0 else 0.0
        incentive_compatible = expected_profit <= 0 and stake_per_node >= min_deterrent
        return {
            "honest_stake": honest_stake,
            "expected_profit_per_batch": expected_profit,
            "expected_loss_per_batch": expected_loss,
            "min_deterrent_stake": min_deterrent,
            "stake_margin": stake_per_node - min_deterrent,
            "incentive_compatible": incentive_compatible,
        }

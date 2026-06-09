import argparse
import asyncio
import pickle
import ssl
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import aiohttp
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
# ВАЖНО: ключи уже были отправлены в чат, поэтому после тестов лучше пересоздать их в Alchemy.
# Сейчас они вписаны прямо в код, как ты попросила.

CHAINS = {
    "ethereum": {
        "network": "ethereum",
        "fee_model": "eip1559",
        "native_symbol": "ETH",
        "rpc_url": "https://eth-mainnet.g.alchemy.com/v2/Z4AidgRCTQJB_GdGSA41b",
        "default_days_back": 365,
        "approx_block_time_sec": 12.0,
        "min_start_block": 12_965_000,
    },
    "bsc": {
        "network": "bsc",
        "fee_model": "legacy",
        "native_symbol": "BNB",
        "rpc_url": "https://bnb-mainnet.g.alchemy.com/v2/KRWhM9ar3V7tK56h1dgPg",
        "default_days_back": 90,
        "approx_block_time_sec": 3.0,
        "min_start_block": 0,
    },
    "polygon": {
        "network": "polygon",
        "fee_model": "eip1559",
        "native_symbol": "POL",  # historically MATIC; native unit is still 18 decimals
        "rpc_url": "https://polygon-mainnet.g.alchemy.com/v2/KRWhM9ar3V7tK56h1dgPg",
        "default_days_back": 180,
        "approx_block_time_sec": 2.0,
        "min_start_block": 0,
    },
}

DEFAULT_BATCH_SIZE = 20
DEFAULT_SLEEP = 0.25
DEFAULT_CHECKPOINT_EVERY_BLOCKS = 2_000
DEFAULT_MAX_RETRIES = 5

MISSING_RETRY_THRESHOLD = 0.20
SSL_CTX = ssl.create_default_context()


class RateLimitExhausted(Exception):
    pass


# -----------------------------------------------------------------------------
# SMALL UTILS
# -----------------------------------------------------------------------------

def utc_now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def hex_to_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value, 16)
    except Exception:
        return default


def wei_to_gwei(value: int | float | None) -> float:
    if not value:
        return 0.0
    return float(value) / 1e9


def wei_to_native(value: int | float | None) -> float:
    if not value:
        return 0.0
    return float(value) / 1e18


def percentile(values: list[int], p: int | float, min_len: int = 1) -> float:
    if len(values) < min_len:
        return 0.0
    return float(np.percentile(values, p))


def median(values: list[int]) -> float:
    if not values:
        return 0.0
    return float(np.median(values))


def mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return float(np.mean(values))


def resolve_rpc_url(chain_name: str) -> str:
    chain = CHAINS[chain_name]
    rpc_url = chain.get("rpc_url")

    if rpc_url:
        return rpc_url.strip()

    raise RuntimeError(f"No RPC URL configured for {chain_name}.")


def estimate_start_block(latest: int, days_back: int, block_time_sec: float, min_start_block: int = 0) -> int:
    blocks_back = int(days_back * 24 * 60 * 60 / block_time_sec)
    return max(min_start_block, latest - blocks_back)


def checkpoint_paths(data_path: Path, network: str) -> tuple[Path, Path]:
    checkpoint_path = data_path / f"{network}_checkpoint.pkl"
    partial_csv_path = data_path / f"{network}_partial.csv"
    return checkpoint_path, partial_csv_path


def load_checkpoint(path: Path) -> tuple[list[dict], set[int], dict]:
    if not path.exists():
        return [], set(), {}

    try:
        with open(path, "rb") as f:
            data = pickle.load(f)

        blocks = data.get("blocks", [])
        numbers = {int(b["number"]) for b in blocks if "number" in b}
        meta = data.get("meta", {})
        last = max(numbers) if numbers else None

        print(f"  Checkpoint loaded: {len(blocks):,} rows | last block: {last}")
        return blocks, numbers, meta

    except Exception as e:
        print(f"  WARNING: checkpoint load failed: {e}")
        return [], set(), {}


def save_checkpoint(blocks: list[dict], checkpoint_path: Path, partial_csv_path: Path, meta: dict) -> None:
    """
    Checkpoint никогда не удаляется автоматически.
    Параллельно пишется partial CSV, чтобы прогресс не жил только в RAM.
    """
    if not blocks:
        return

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_pkl = checkpoint_path.with_suffix(".tmp.pkl")
    tmp_csv = partial_csv_path.with_suffix(".tmp.csv")

    try:
        with open(tmp_pkl, "wb") as f:
            pickle.dump({"blocks": blocks, "meta": meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_pkl.replace(checkpoint_path)

        df = (
            pd.DataFrame(blocks)
            .drop_duplicates(subset=["number"])
            .sort_values("number")
            .reset_index(drop=True)
        )
        df.to_csv(tmp_csv, index=False)
        tmp_csv.replace(partial_csv_path)

    except Exception as e:
        print(f"  WARNING: checkpoint save failed: {e}")


def check_missing(collected: set[int], expected: list[int]) -> tuple[set[int], float]:
    expected_set = set(expected)
    missing = expected_set - collected
    rate = len(missing) / len(expected_set) if expected_set else 0.0
    return missing, rate


# -----------------------------------------------------------------------------
# JSON-RPC
# -----------------------------------------------------------------------------

async def rpc_batch(
    session: aiohttp.ClientSession,
    url: str,
    payload: list[dict],
    retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict | None]:
    if not payload:
        return []

    consecutive_429 = 0

    for attempt in range(retries):
        try:
            async with session.post(url, json=payload) as resp:
                status = resp.status
                text = await resp.text()

                if status == 429:
                    consecutive_429 += 1
                    wait = min(60.0, 2.0 ** attempt)
                    print(f"  HTTP 429 rate limit, waiting {wait:.1f}s...")
                    await asyncio.sleep(wait)

                    if consecutive_429 >= 5:
                        raise RateLimitExhausted("Too many consecutive HTTP 429 responses")

                    continue

                if status < 200 or status >= 300:
                    preview = text[:500].replace("\n", " ")
                    raise ValueError(f"HTTP {status} from RPC. Body: {preview}")

                if not text.strip():
                    raise ValueError("Empty response body from RPC")

                try:
                    data = await resp.json(content_type=None)
                except Exception:
                    preview = text[:500].replace("\n", " ")
                    raise ValueError(f"Non-JSON RPC response. Body: {preview}")

            # Некоторые RPC на одиночный batch-запрос возвращают dict, а не list.
            # Нормализуем, чтобы eth_blockNumber работал стабильно.
            if isinstance(data, dict):
                data = [data]

            if not isinstance(data, list):
                raise ValueError(
                    f"Unexpected RPC response type: {type(data).__name__}: {str(data)[:500]}"
                )

            by_id = {
                item.get("id"): item
                for item in data
                if isinstance(item, dict)
            }

            ordered = [by_id.get(req["id"]) for req in payload]

            errors = [
                r for r in ordered
                if isinstance(r, dict) and "error" in r
            ]

            if errors:
                first_error = errors[0].get("error", {})
                code = first_error.get("code")
                message = str(first_error.get("message", ""))

                if (
                    code == 429
                    or "rate" in message.lower()
                    or "too many" in message.lower()
                ):
                    wait = min(60.0, 2.0 ** attempt)
                    print(f"  RPC rate limit, waiting {wait:.1f}s...")
                    await asyncio.sleep(wait)
                    continue

                raise ValueError(f"RPC error: code={code}, message={message}")

            return ordered

        except RateLimitExhausted:
            raise

        except Exception as e:
            wait = min(30.0, 1.5 * (attempt + 1))
            print(
                f"  Batch attempt {attempt + 1}/{retries} failed: {e}; "
                f"waiting {wait:.1f}s"
            )
            await asyncio.sleep(wait)

    return [None] * len(payload)


async def rpc_single(session: aiohttp.ClientSession, url: str, method: str, params: list[Any] | None = None) -> Any:
    payload = [{"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}]
    result = await rpc_batch(session, url, payload)
    item = result[0]

    if not item or "error" in item:
        raise RuntimeError(f"RPC call failed: {method}: {item}")

    return item.get("result")


async def get_latest_block(session: aiohttp.ClientSession, url: str) -> int:
    result = await rpc_single(session, url, "eth_blockNumber", [])
    return int(result, 16)


async def fetch_blocks(session: aiohttp.ClientSession, url: str, block_numbers: list[int]) -> list[dict | None]:
    payload = [
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "eth_getBlockByNumber",
            "params": [hex(num), True],
        }
        for i, num in enumerate(block_numbers)
    ]
    response = await rpc_batch(session, url, payload)
    return [item.get("result") if item and not item.get("error") else None for item in response]


async def fetch_block_receipts(
    session: aiohttp.ClientSession,
    url: str,
    block_numbers: list[int],
) -> list[list[dict] | None]:
    """
    Использует eth_getBlockReceipts, если RPC поддерживает метод.
    Если не поддерживает, возвращает None по блоку, а parser использует fallback по tx fields.
    """
    payload = [
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "eth_getBlockReceipts",
            "params": [hex(num)],
        }
        for i, num in enumerate(block_numbers)
    ]
    response = await rpc_batch(session, url, payload)

    receipts_by_block: list[list[dict] | None] = []
    unsupported = False

    for item in response:
        if not item:
            receipts_by_block.append(None)
            continue

        if item.get("error"):
            msg = str(item.get("error", {}).get("message", "")).lower()
            if "method" in msg and ("not" in msg or "unsupported" in msg):
                unsupported = True
            receipts_by_block.append(None)
            continue

        result = item.get("result")
        receipts_by_block.append(result if isinstance(result, list) else None)

    if unsupported:
        print("  Provider does not support eth_getBlockReceipts; using tx-field fallback for this batch")

    return receipts_by_block


# -----------------------------------------------------------------------------
# PARSING
# -----------------------------------------------------------------------------

def make_receipt_map(receipts: list[dict] | None) -> dict[str, dict]:
    if not receipts:
        return {}

    result = {}

    for r in receipts:
        tx_hash = r.get("transactionHash")
        if tx_hash:
            result[tx_hash.lower()] = r

    return result


def parse_block(
    block_data: dict,
    receipts: list[dict] | None,
    network: str,
    fee_model: str,
    native_symbol: str,
    source: str,
) -> dict | None:
    try:
        gas_used = hex_to_int(block_data.get("gasUsed"))
        gas_limit = hex_to_int(block_data.get("gasLimit"))
        timestamp = hex_to_int(block_data.get("timestamp"))
        block_num = hex_to_int(block_data.get("number"))

        if gas_limit <= 0 or timestamp <= 0:
            return None

        base_fee = None
        if block_data.get("baseFeePerGas") is not None:
            base_fee = hex_to_int(block_data.get("baseFeePerGas"))

        transactions = block_data.get("transactions", []) or []
        tx_count = len(transactions)
        receipt_map = make_receipt_map(receipts)

        effective_gas_prices = []
        tx_fees_native = []
        actual_gas_used_txs = []
        tips = []

        type2_count = 0
        legacy_count = 0
        failed_count = 0
        contract_creation_count = 0
        simple_transfer_count = 0

        for tx in transactions:
            if not isinstance(tx, dict):
                continue

            tx_hash = str(tx.get("hash", "")).lower()
            receipt = receipt_map.get(tx_hash)

            tx_type = hex_to_int(tx.get("type", "0x0"))
            tx_to = tx.get("to")
            tx_input = tx.get("input") or "0x"

            if tx_type == 2:
                type2_count += 1
            else:
                legacy_count += 1

            if tx_to is None:
                contract_creation_count += 1
            elif tx_input == "0x":
                simple_transfer_count += 1

            # Prefer actual effectiveGasPrice from receipt.
            effective = 0
            actual_gas_used = 0

            if receipt:
                effective = hex_to_int(receipt.get("effectiveGasPrice"))
                actual_gas_used = hex_to_int(receipt.get("gasUsed"))
                status = receipt.get("status")

                if status is not None and hex_to_int(status) == 0:
                    failed_count += 1

            # Fallback: tx fields. Хорошо для gas-price target, но не идеально для exact fee.
            if effective <= 0:
                if tx_type == 2 and base_fee and base_fee > 0:
                    max_fee = hex_to_int(tx.get("maxFeePerGas"))
                    max_tip = hex_to_int(tx.get("maxPriorityFeePerGas"))

                    if max_fee >= base_fee:
                        effective_tip = min(max_tip, max_fee - base_fee)
                        effective = base_fee + max(0, effective_tip)
                else:
                    effective = hex_to_int(tx.get("gasPrice"))

            if effective > 0:
                effective_gas_prices.append(effective)

                if fee_model == "eip1559" and base_fee and base_fee > 0:
                    tip = max(0, effective - base_fee)
                    if tip > 0:
                        tips.append(tip)

            if actual_gas_used > 0:
                actual_gas_used_txs.append(actual_gas_used)

                if effective > 0:
                    tx_fees_native.append(wei_to_native(actual_gas_used * effective))

        median_effective = median(effective_gas_prices)
        mean_effective = mean(effective_gas_prices)
        p25_effective = percentile(effective_gas_prices, 25, min_len=4)
        p75_effective = percentile(effective_gas_prices, 75, min_len=4)
        p90_effective = percentile(effective_gas_prices, 90, min_len=10)
        p95_effective = percentile(effective_gas_prices, 95, min_len=20)

        # Backward-compatible target:
        # - EIP-1559 chains: base fee as main gas-price series.
        # - Legacy chains like BSC: median actual effective gas price.
        if fee_model == "eip1559" and base_fee and base_fee > 0:
            gas_price_gwei = wei_to_gwei(base_fee)
        else:
            gas_price_gwei = wei_to_gwei(median_effective)

        total_fee_native = float(np.sum(tx_fees_native)) if tx_fees_native else 0.0

        return {
            "network": network,
            "number": block_num,
            "timestamp": timestamp,
            "datetime": pd.Timestamp(timestamp, unit="s", tz="UTC"),
            "native_symbol": native_symbol,
            "fee_model": fee_model,

            "gas_used": gas_used,
            "gas_limit": gas_limit,
            "utilization": gas_used / gas_limit if gas_limit else 0.0,

            "transaction_count": tx_count,
            "type2_count": type2_count,
            "legacy_count": legacy_count,
            "type2_ratio": type2_count / tx_count if tx_count else 0.0,
            "legacy_ratio": legacy_count / tx_count if tx_count else 0.0,
            "failed_tx_count": failed_count,
            "failed_tx_ratio": failed_count / tx_count if tx_count else 0.0,
            "contract_creation_count": contract_creation_count,
            "contract_creation_ratio": contract_creation_count / tx_count if tx_count else 0.0,
            "simple_transfer_count": simple_transfer_count,
            "simple_transfer_ratio": simple_transfer_count / tx_count if tx_count else 0.0,

            "base_fee_per_gas": base_fee or 0,
            "base_fee_gwei": wei_to_gwei(base_fee),

            "gas_price_gwei": gas_price_gwei,
            "median_effective_gas_price_gwei": wei_to_gwei(median_effective),
            "mean_effective_gas_price_gwei": wei_to_gwei(mean_effective),
            "p25_effective_gas_price_gwei": wei_to_gwei(p25_effective),
            "p75_effective_gas_price_gwei": wei_to_gwei(p75_effective),
            "p90_effective_gas_price_gwei": wei_to_gwei(p90_effective),
            "p95_effective_gas_price_gwei": wei_to_gwei(p95_effective),

            "median_tip_gwei": wei_to_gwei(median(tips)),
            "mean_tip_gwei": wei_to_gwei(mean(tips)),
            "tip_p25_gwei": wei_to_gwei(percentile(tips, 25, min_len=4)),
            "tip_p75_gwei": wei_to_gwei(percentile(tips, 75, min_len=4)),
            "tip_p90_gwei": wei_to_gwei(percentile(tips, 90, min_len=10)),
            "tip_tx_count": len(tips),

            "total_fee_native": total_fee_native,
            "mean_fee_native": float(np.mean(tx_fees_native)) if tx_fees_native else 0.0,
            "median_fee_native": float(np.median(tx_fees_native)) if tx_fees_native else 0.0,
            "p90_fee_native": float(np.percentile(tx_fees_native, 90)) if len(tx_fees_native) >= 10 else 0.0,
            "receipt_coverage_ratio": len(receipt_map) / tx_count if tx_count else 0.0,
            "actual_gas_used_tx_count": len(actual_gas_used_txs),
            "mean_actual_gas_used_tx": float(np.mean(actual_gas_used_txs)) if actual_gas_used_txs else 0.0,
            "median_actual_gas_used_tx": float(np.median(actual_gas_used_txs)) if actual_gas_used_txs else 0.0,

            "source": source,
        }

    except Exception as e:
        print(f"  Parse error at block {block_data.get('number')}: {e}")
        return None


# -----------------------------------------------------------------------------
# COLLECTION
# -----------------------------------------------------------------------------

async def collect_chain(
    chain_name: str,
    days_back: int | None,
    start_block: int | None,
    end_block: int | None,
    batch_size: int,
    sleep_sec: float,
    checkpoint_every: int,
    data_dir: str,
    fetch_receipts: bool,
) -> pd.DataFrame:
    if chain_name not in CHAINS:
        raise ValueError(f"Unsupported chain: {chain_name}. Choose from: {', '.join(CHAINS)}")

    chain = CHAINS[chain_name]
    network = chain["network"]
    fee_model = chain["fee_model"]
    native_symbol = chain["native_symbol"]
    rpc_url = resolve_rpc_url(chain_name)

    data_path = Path(data_dir).resolve()
    data_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path, partial_csv_path = checkpoint_paths(data_path, network)

    connector = aiohttp.TCPConnector(limit=8, force_close=False, ssl=SSL_CTX)
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        latest = await get_latest_block(session, rpc_url)

        if end_block is None:
            end_block = latest
        else:
            end_block = min(end_block, latest)

        if start_block is None:
            actual_days_back = days_back if days_back is not None else chain["default_days_back"]
            start_block = estimate_start_block(
                latest=end_block,
                days_back=actual_days_back,
                block_time_sec=chain["approx_block_time_sec"],
                min_start_block=chain["min_start_block"],
            )

        if start_block >= end_block:
            raise ValueError(f"start_block must be lower than end_block: {start_block} >= {end_block}")

        all_block_numbers = list(range(start_block, end_block + 1))

        existing_blocks, existing_numbers, old_meta = load_checkpoint(checkpoint_path)
        remaining = [n for n in all_block_numbers if n not in existing_numbers]

        blocks = list(existing_blocks)
        errors = 0

        meta = {
            **old_meta,
            "network": network,
            "fee_model": fee_model,
            "native_symbol": native_symbol,
            "start_block": start_block,
            "end_block": end_block,
            "latest_seen_block": latest,
            "fetch_receipts": fetch_receipts,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        print(f"\n{'=' * 72}")
        print(f"  Network       : {network}")
        print(f"  Fee model     : {fee_model}")
        print(f"  Latest block  : {latest:,}")
        print(f"  Start block   : {start_block:,}")
        print(f"  End block     : {end_block:,}")
        print(f"  Total range   : {len(all_block_numbers):,} blocks")
        print(f"  Already saved : {len(existing_numbers):,} blocks")
        print(f"  To fetch      : {len(remaining):,} blocks")
        print(f"  Checkpoint    : {checkpoint_path.name}")
        print(f"  Partial CSV   : {partial_csv_path.name}")
        print(f"{'=' * 72}\n")

        if not remaining:
            print("  Nothing to fetch. Writing final CSV from checkpoint data.")

        else:
            for offset in range(0, len(remaining), batch_size):
                batch_nums = remaining[offset: offset + batch_size]

                try:
                    raw_blocks = await fetch_blocks(session, rpc_url, batch_nums)

                    if fetch_receipts:
                        receipts_by_block = await fetch_block_receipts(session, rpc_url, batch_nums)
                    else:
                        receipts_by_block = [None] * len(batch_nums)

                except RateLimitExhausted:
                    save_checkpoint(blocks, checkpoint_path, partial_csv_path, meta)
                    print("  Rate limit exhausted. Checkpoint preserved.")
                    break

                for raw, receipts in zip(raw_blocks, receipts_by_block):
                    if not raw:
                        errors += 1
                        continue

                    parsed = parse_block(
                        block_data=raw,
                        receipts=receipts,
                        network=network,
                        fee_model=fee_model,
                        native_symbol=native_symbol,
                        source="alchemy_or_rpc",
                    )

                    if parsed:
                        blocks.append(parsed)
                    else:
                        errors += 1

                done = offset + len(batch_nums)
                should_checkpoint = (
                    done % checkpoint_every == 0
                    or done >= len(remaining)
                )

                if should_checkpoint:
                    meta["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                    meta["fetched_this_run"] = done
                    meta["errors_this_run"] = errors
                    save_checkpoint(blocks, checkpoint_path, partial_csv_path, meta)

                    unique_count = len({b["number"] for b in blocks if "number" in b})
                    pct = done / len(remaining) * 100 if remaining else 100.0
                    last = max((b["number"] for b in blocks), default=None)
                    print(
                        f"  {network}: {unique_count:,} unique rows | "
                        f"run progress {pct:.1f}% | last block {last} | errors {errors}"
                    )

                if sleep_sec > 0:
                    await asyncio.sleep(sleep_sec)

    if not blocks:
        print("  No blocks collected.")
        return pd.DataFrame()

    df = (
        pd.DataFrame(blocks)
        .drop_duplicates(subset=["number"])
        .sort_values("number")
        .reset_index(drop=True)
    )

    expected_numbers = list(range(start_block, end_block + 1))
    missing, missing_rate = check_missing(set(df["number"].tolist()), expected_numbers)

    print(f"\n  Collected : {len(df):,} / {len(expected_numbers):,} blocks")
    print(f"  Missing   : {len(missing):,} ({missing_rate * 100:.2f}%)")

    if missing_rate >= MISSING_RETRY_THRESHOLD:
        print("  WARNING: missing rate is high. Keeping checkpoint and partial CSV for resume/debug.")

    final_path = Path(data_dir).resolve() / f"{network}_historical_{utc_now_tag()}.csv"
    df.to_csv(final_path, index=False)

    # Важно: checkpoint НЕ удаляется после успешного завершения.
    print(f"\n  Final CSV saved  -> {final_path}")
    print(f"  Checkpoint kept  -> {checkpoint_path}")
    print(f"  Partial CSV kept -> {partial_csv_path}")

    return df


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Collect EVM block gas data for Ethereum, BSC, or Polygon.")
    parser.add_argument("--chain", choices=sorted(CHAINS.keys()), required=True)
    parser.add_argument("--days-back", type=int, default=None, help="Period to collect if --start-block is not set.")
    parser.add_argument("--start-block", type=int, default=None)
    parser.add_argument("--end-block", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--sleep", type=float, default=DEFAULT_SLEEP)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY_BLOCKS)
    parser.add_argument("--data-dir", default=str(Path(__file__).parent.parent / "data"))
    parser.add_argument(
        "--no-receipts",
        action="store_true",
        help="Do not fetch eth_getBlockReceipts. Faster, but total_fee_native/failures will be unavailable.",
    )

    args = parser.parse_args()

    try:
        asyncio.run(
            collect_chain(
                chain_name=args.chain,
                days_back=args.days_back,
                start_block=args.start_block,
                end_block=args.end_block,
                batch_size=args.batch_size,
                sleep_sec=args.sleep,
                checkpoint_every=args.checkpoint_every,
                data_dir=args.data_dir,
                fetch_receipts=not args.no_receipts,
            )
        )

    except KeyboardInterrupt:
        print("\n  Interrupted. Checkpoint and partial CSV are preserved.")

    except Exception as e:
        print(f"\n  FATAL: {e}")
        raise


if __name__ == "__main__":
    main()


"""CLI script to audit stock.arjum.com (IDX Edge) and zapi.ink connectivity and quotas."""

import argparse

from hermes_idx.clients.idx_edge import IdxEdgeClient, get_idx_edge_remaining_quota
from hermes_idx.clients.zapi import ZapiClient, get_zapi_usage_summary
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db


def main() -> int:
    """Run API connectivity audit or dry-run quota inspection."""
    parser = argparse.ArgumentParser(
        description="Audit stock.arjum.com and zapi.ink API connectivity and quotas."
    )
    parser.add_argument(
        "--idx-endpoint",
        default="/api/screener/latest",
        help="IDX Edge endpoint to probe.",
    )
    parser.add_argument(
        "--zapi-endpoint",
        default="/v1/finance:idx/suspension",
        help="Zapi endpoint to probe.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip HTTP requests and print current DB quota status.",
    )
    args = parser.parse_args()

    settings = load_settings()
    db_path = settings.env.db_path
    init_db(db_path)

    idx_remaining = get_idx_edge_remaining_quota(
        db_path, daily_quota=settings.app.idx_edge_daily_quota
    )
    zapi_summary = get_zapi_usage_summary(
        db_path,
        daily_cap=settings.app.zapi_daily_hard_cap,
        monthly_quota=settings.app.zapi_monthly_quota,
    )

    if args.dry_run:
        print(
            f"[DRY_RUN] idx_edge_remaining={idx_remaining}/{settings.app.idx_edge_daily_quota} "
            f"zapi_daily={zapi_summary.daily_used}/{settings.app.zapi_daily_hard_cap} "
            f"zapi_monthly={zapi_summary.monthly_used}/{settings.app.zapi_monthly_quota}"
        )
        return 0

    if not settings.env.idx_edge_api_key:
        print(
            f"[SKIPPED_NO_API_KEY] idx_edge endpoint={args.idx_endpoint} "
            f"remaining={idx_remaining}/{settings.app.idx_edge_daily_quota}"
        )
    else:
        idx_client = IdxEdgeClient(
            api_key=settings.env.idx_edge_api_key,
            db_path=db_path,
            base_url=settings.app.idx_edge_base_url,
            daily_quota=settings.app.idx_edge_daily_quota,
        )
        idx_res = idx_client.get(args.idx_endpoint)
        idx_remaining = get_idx_edge_remaining_quota(
            db_path, daily_quota=settings.app.idx_edge_daily_quota
        )
        print(
            f"[IDX_EDGE] status={idx_res.status_code} ok={idx_res.ok} "
            f"alert_needed={idx_res.alert_needed} remaining={idx_remaining}/{settings.app.idx_edge_daily_quota}"
        )

    if not settings.env.zapi_api_key:
        print(
            f"[SKIPPED_NO_API_KEY] zapi endpoint={args.zapi_endpoint} "
            f"monthly_remaining={zapi_summary.monthly_remaining}/{settings.app.zapi_monthly_quota}"
        )
    else:
        zapi_client = ZapiClient(
            api_key=settings.env.zapi_api_key,
            db_path=db_path,
            base_url=settings.app.zapi_base_url,
            daily_cap=settings.app.zapi_daily_hard_cap,
            monthly_quota=settings.app.zapi_monthly_quota,
            idx_max_cost=settings.app.zapi_idx_max_cost,
            pluang_stockbit_max_cost=settings.app.zapi_pluang_stockbit_max_cost,
        )
        zapi_res = zapi_client.get(source_group="IDX", endpoint=args.zapi_endpoint)
        zapi_summary = get_zapi_usage_summary(
            db_path,
            daily_cap=settings.app.zapi_daily_hard_cap,
            monthly_quota=settings.app.zapi_monthly_quota,
        )
        print(
            f"[ZAPI] status={zapi_res.status_code} ok={zapi_res.ok} "
            f"alert_needed={zapi_res.alert_needed} fallback_mode={zapi_res.fallback_mode} "
            f"monthly_remaining={zapi_summary.monthly_remaining}/{settings.app.zapi_monthly_quota}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

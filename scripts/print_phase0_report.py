import json
from pathlib import Path

d = json.loads(Path(r"D:\Competition\shein\artifacts\data_profile.json").read_text(encoding="utf-8"))

print("=== CONTRACT ===")
for k, v in d["contract_check"].items():
    if not isinstance(v, list):
        print(f"  {k}: {v}")

print("\n=== HARDWARE ===")
print(json.dumps(d["hardware"], ensure_ascii=False, indent=2))

print("\n=== AUTO DROPPED CONSTANT COLS ===")
print(d["auto_dropped_constant_cols"])

print("\n=== SPECIAL FIELDS ===")
print(json.dumps(d["special_fields"], ensure_ascii=False, indent=2))

print("\n=== TARGET & TIME SUMMARY ===")
print(json.dumps(d["target_summary"], ensure_ascii=False, indent=2))

print("\n=== CARRIER COMPARISON (lgs_company_nm) ===")
print(f"{'carrier':<12} {'train_n':>10} {'tr%':>7} {'test_n':>10} {'te%':>7} {'mean':>7} {'std':>7} {'cv':>7} {'p90':>7} {'p97':>7}")
for c in d["carrier_comparison"]:
    print(
        f"{c['lgs_company_nm']:<12} {c['train_n']:>10,} {c['train_share']*100:>6.2f}% "
        f"{c['test_n']:>10,} {c['test_share']*100:>6.2f}% "
        f"{str(c.get('train_y_mean')):>7} {str(c.get('train_y_std')):>7} "
        f"{str(c.get('train_y_cv')):>7} {str(c.get('train_y_p90')):>7} {str(c.get('train_y_p97')):>7}"
    )

print("\n=== UNSEEN CATEGORY PROFILE ===")
print(f"{'col':<22} {'tr_uniq':>10} {'te_uniq':>10} {'unseen_cat':>10} {'unseen_row':>10} {'unseen_%':>9}")
for col, info in sorted(d["unseen_category_profile"].items(), key=lambda kv: kv[1]["unseen_row_ratio"], reverse=True):
    print(
        f"{col:<22} {info['train_n_unique']:>10,} {info['test_n_unique']:>10,} "
        f"{info['unseen_code_count']:>10,} {info['unseen_row_count']:>10,} "
        f"{info['unseen_row_ratio']*100:>8.4f}%"
    )

print("\n=== PRE-ISSUE HOURS & TEST TIME ===")
print("pre_issue_hours:", json.dumps(d["pre_issue_hours_distribution"], ensure_ascii=False))
print("test_time_summary:", json.dumps(d["test_time_summary"], ensure_ascii=False))

print("\n=== STAGE 43 COLS (NON-NULL > 0) ===")
all_null = []
for s in d["stage_timestamp_profile_sorted"]:
    if s["non_null_count"] == 0:
        all_null.append(f"#{s['col_idx_1based']} {s['col']}")
        continue
    print(
        f"#{s['col_idx_1based']:>2} {s['col']:<28} nn={s['non_null_rate']*100:6.2f}% "
        f"inv<0={s['neg_vs_issue_rate_among_non_null']*100:6.2f}% "
        f"[-60s,0)={s['neg_le60s_count']:>9,} <-60s={s['neg_gt60s_count']:>9,}"
    )
print("ALL NULL STAGE COLS:", all_null)

print("\n=== DAILY TRUNCATION CURVE (Sample: first 5 + mid + last 12) ===")
dc = d["daily_truncation_curve"]
for r in dc[:5] + dc[20:25] + dc[-12:]:
    print(r)

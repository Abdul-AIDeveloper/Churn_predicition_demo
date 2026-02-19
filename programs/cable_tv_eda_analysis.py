#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cable_tv_eda_analysis.py

Quick-and-dirty EDA on the 6-month subscriber dump from the TN-region LCOs.
Focus areas: revenue leakage, churn signals, plan mix, payment behaviour.

Usage:
    python cable_tv_eda_analysis.py

Outputs 9-10 PNG charts into J:\subversepay\data\

Author  : Abdul Raheem
Created : Feb 2026
Updated : 18-Feb-2026
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless -- change to TkAgg if you want popups
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings

warnings.filterwarnings("ignore")

 
# paths & globals
 
DATA_PATH = r"J:\subversepay\data\subscribers_1000_6months_TN.csv"
OUT = r"J:\subversepay\data"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]

# colour maps I like -- keeps things consistent
STATUS_CLR = {
    "Active": "#2ecc71",
    "Pending": "#f39c12",
    "Missed": "#e74c3c",
    "Cancelled": "#8e44ad",
}
PLAN_CLR = {
    "Basic SD": "#3498db",
    "Basic HD": "#2980b9",
    "Premium SD": "#e67e22",
    "Premium HD": "#e74c3c",
}

# matplotlib defaults
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 15,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


 
# helpers
 
def save(fig, name):
    """save + close so we don't leak memory on 10 figs"""
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  >> saved {name}")


def hr(char="-", n=70):
    print(char * n)


def pct(part, whole):
    """safe percentage"""
    return (part / whole * 100) if whole else 0.0


 
# load & prep
 
def load_data():
    df = pd.read_csv(DATA_PATH)

    # dates are DD/MM/YYYY in the csv
    for c in ["Start Date", "Expiry Date", "Last Payment Date"]:
        df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")

    df["month_num"] = df["Start Date"].dt.month
    df["month"] = df["Start Date"].dt.strftime("%b")

    # how many days *before* the billing period did they pay?
    # positive = paid early, negative = paid late (shouldn't happen in this data but just in case)
    df["pay_lead_days"] = (df["Start Date"] - df["Last Payment Date"]).dt.days

    return df


 
# 1) overview
 
def print_overview(df):
    hr("=")
    print(" CABLE TV SUBSCRIBER DATA -- 6 MONTH EDA")
    hr("=")
    n_subs = df["Subscriber ID"].nunique()
    print(f"  rows           : {len(df):,}")
    print(f"  subscribers    : {n_subs:,}")
    t0 = df["Start Date"].min().strftime("%b %Y")
    t1 = df["Start Date"].max().strftime("%b %Y")
    print(f"  period         : {t0} to {t1}")
    print(f"  plans          : {', '.join(sorted(df['Plan Name'].unique()))}")
    print(f"  LCO codes      : {df['LCO Code'].nunique()}")
    print(f"  statuses       : {', '.join(sorted(df['Payment Status'].unique()))}")

    print()
    print("  plan breakdown (unique subs):")
    for plan, grp in df.groupby("Plan Name"):
        n = grp["Subscriber ID"].nunique()
        amt = grp["Amount"].iloc[0]
        print(f"    {plan:15s}  {n:4d} subs   Rs.{amt}/mo")

    print()
    print("  payment status counts:")
    for status, cnt in df["Payment Status"].value_counts().items():
        print(f"    {status:12s}  {cnt:5,}  ({pct(cnt, len(df)):.1f}%)")
    print()


 
# 2) revenue & collection
 
def analyse_revenue(df):
    hr()
    print(" REVENUE & COLLECTION RATE")
    hr()

    # only "Active" = money actually collected (Pending/Missed = not yet / not paid)
    rev = (
        df[df["Payment Status"] == "Active"]
        .groupby("month")["Amount"]
        .sum()
        .reindex(MONTHS, fill_value=0)
    )
    possible = df.groupby("month")["Amount"].sum().reindex(MONTHS, fill_value=0)
    coll_rate = rev / possible * 100

    for m in MONTHS:
        print(f"    {m}:  Rs.{rev[m]:>9,.0f}   collection {coll_rate[m]:.1f}%")

    print(f"\n  6-month total  : Rs.{rev.sum():,.0f}")
    print(f"  avg monthly    : Rs.{rev.mean():,.0f}")
    print(f"  avg collection : {coll_rate.mean():.1f}%")

    # --- chart ---
    fig, ax1 = plt.subplots(figsize=(10, 5))

    bars = ax1.bar(MONTHS, rev.values, color="#2ecc71", alpha=0.85, label="Revenue", zorder=3)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue (Rs.)", color="#2ecc71")
    ax1.tick_params(axis="y", labelcolor="#2ecc71")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))

    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 500,
                 f"Rs.{h:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot(MONTHS, coll_rate.values, "o-", color="#e74c3c", lw=2.5, ms=8, label="Collection %", zorder=4)
    ax2.set_ylabel("Collection Rate (%)", color="#e74c3c")
    ax2.tick_params(axis="y", labelcolor="#e74c3c")
    ax2.set_ylim(40, 100)

    fig.suptitle("Monthly Revenue & Collection Rate  (Jan-Jun 2025)", fontweight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
    fig.tight_layout()
    save(fig, "fig1_revenue_collection.png")

    return rev, possible, coll_rate


 
# 3) plan mix
 
def analyse_plans(df):
    hr()
    print(" PLAN POPULARITY & REVENUE SPLIT")
    hr()

    plan_rev = (
        df[df["Payment Status"] == "Active"]
        .groupby("Plan Name")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )
    plan_subs = df.groupby("Plan Name")["Subscriber ID"].nunique().sort_values(ascending=False)

    for p, r in plan_rev.items():
        print(f"    {p:15s}  Rs.{r:>10,.0f}  ({pct(r, plan_rev.sum()):.1f}%)")

    # --- chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # pie -- subscriber count
    clrs = [PLAN_CLR.get(p, "#95a5a6") for p in plan_subs.index]
    wedges, txts, autotxts = ax1.pie(
        plan_subs.values, labels=plan_subs.index, autopct="%1.1f%%",
        colors=clrs, startangle=140, pctdistance=0.75,
        wedgeprops={"linewidth": 2, "edgecolor": "white"},
    )
    for t in autotxts:
        t.set_fontweight("bold")
    ax1.set_title("Subscriber Distribution by Plan", fontweight="bold")

    # horizontal bar -- revenue
    clrs2 = [PLAN_CLR.get(p, "#95a5a6") for p in plan_rev.index]
    brs = ax2.barh(plan_rev.index, plan_rev.values, color=clrs2, edgecolor="white", lw=1.5)
    ax2.set_xlabel("Revenue (Rs.)")
    ax2.set_title("Revenue Contribution by Plan", fontweight="bold")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1000:.0f}K"))
    for b, v in zip(brs, plan_rev.values):
        ax2.text(v + 500, b.get_y() + b.get_height() / 2,
                 f"Rs.{v:,.0f}", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig2_plan_popularity.png")

    return plan_subs, plan_rev


 
# 4) payment status trends
 
def analyse_status_trends(df):
    hr()
    print(" PAYMENT STATUS TRENDS")
    hr()

    cross = (
        df.groupby(["month", "Payment Status"])
        .size()
        .unstack(fill_value=0)
        .reindex(MONTHS)
    )
    cross_pct = cross.div(cross.sum(axis=1), axis=0) * 100

    for m in MONTHS:
        parts = "  |  ".join(f"{s}: {cross_pct.loc[m, s]:.1f}%" for s in cross_pct.columns)
        print(f"    {m}  {parts}")

    # quick trend check
    a0 = cross_pct["Active"].iloc[0]
    a5 = cross_pct["Active"].iloc[-1]
    delta = a5 - a0
    direction = "UP" if delta > 0 else "DOWN"
    print(f"\n  Active rate: {a0:.1f}% (Jan) -> {a5:.1f}% (Jun)  [{direction} {abs(delta):.1f}pp]")

    # --- chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    order = ["Active", "Pending", "Missed", "Cancelled"]
    bot = np.zeros(len(MONTHS))
    for s in order:
        if s not in cross.columns:
            continue
        vals = cross[s].values
        ax1.bar(MONTHS, vals, bottom=bot, label=s,
                color=STATUS_CLR.get(s, "#aaa"), edgecolor="white", lw=0.5)
        bot += vals
    ax1.set_xlabel("Month")
    ax1.set_ylabel("# Subscribers")
    ax1.set_title("Payment Status (counts)", fontweight="bold")
    ax1.legend(loc="upper right")

    for s in order:
        if s not in cross_pct.columns:
            continue
        ax2.plot(MONTHS, cross_pct[s].values, "o-",
                 color=STATUS_CLR.get(s, "#aaa"), lw=2.5, ms=7, label=s)
    ax2.set_xlabel("Month")
    ax2.set_ylabel("%")
    ax2.set_title("Payment Status Trends (%)", fontweight="bold")
    ax2.legend()
    ax2.set_ylim(0, 80)

    fig.tight_layout()
    save(fig, "fig3_payment_status_trends.png")

    return cross, cross_pct


 
# 5) churn risk scoring
 
def analyse_churn(df):
    hr()
    print(" CHURN RISK (last 3 months)")
    hr()

    # look at apr/may/jun only -- count how many months were non-Active
    recent = df[df["month_num"].isin([4, 5, 6])]
    scores = (
        recent.groupby("Subscriber ID")
        .apply(lambda g: (g["Payment Status"] != "Active").sum())
        .reset_index(name="bad_months")
    )
    # bucket it
    bins = [-1, 0, 1, 2, 3]
    labels = ["Low", "Medium", "High", "Critical"]
    scores["risk"] = pd.cut(scores["bad_months"], bins=bins, labels=labels)

    rdist = scores["risk"].value_counts().reindex(labels, fill_value=0)
    for lvl, cnt in rdist.items():
        print(f"    {lvl:10s}  {cnt:4d}  ({pct(cnt, rdist.sum()):.1f}%)")

    # who's in trouble?
    bad_ids = scores[scores["risk"].isin(["High", "Critical"])]["Subscriber ID"]
    bad_detail = df[df["Subscriber ID"].isin(bad_ids)]
    june_risk_rev = bad_detail[bad_detail["month_num"] == 6]["Amount"].sum()

    print(f"\n  high+critical : {len(bad_ids)} subscribers")
    print(f"  revenue at risk (june): Rs.{june_risk_rev:,.0f}")

    # break down by plan
    print("  by plan:")
    for p, g in bad_detail.groupby("Plan Name"):
        print(f"    {p:15s}  {g['Subscriber ID'].nunique():4d}")

    # --- chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    rclr = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c", "Critical": "#8e44ad"}

    ax1.pie(rdist.values, labels=rdist.index, autopct="%1.1f%%",
            colors=[rclr[r] for r in rdist.index],
            startangle=140, pctdistance=0.75,
            wedgeprops={"linewidth": 2, "edgecolor": "white"})
    for t in ax1.texts:
        if "%" in t.get_text():
            t.set_fontweight("bold")
    ax1.set_title("Churn Risk Distribution\n(Apr-Jun behaviour)", fontweight="bold")

    # risk rate per plan
    risk_per_plan = bad_detail.groupby("Plan Name")["Subscriber ID"].nunique()
    total_per_plan = df.groupby("Plan Name")["Subscriber ID"].nunique()
    risk_pct = (risk_per_plan / total_per_plan * 100).sort_values()

    brs = ax2.barh(risk_pct.index, risk_pct.values,
                   color=[PLAN_CLR.get(p, "#95a5a6") for p in risk_pct.index],
                   edgecolor="white", lw=1.5)
    ax2.set_xlabel("% subscribers at High/Critical risk")
    ax2.set_title("Churn Risk Rate by Plan", fontweight="bold")
    for b, v in zip(brs, risk_pct.values):
        ax2.text(v + 0.3, b.get_y() + b.get_height() / 2,
                 f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig4_churn_risk.png")

    return scores, bad_ids, rdist


 
# 6) outstanding amounts
 
def analyse_outstanding(df):
    hr()
    print(" OUTSTANDING AMOUNTS")
    hr()

    monthly_total = df.groupby("month")["Outstanding Amount"].sum().reindex(MONTHS)
    monthly_avg = df.groupby("month")["Outstanding Amount"].mean().reindex(MONTHS)
    monthly_count = (
        df[df["Outstanding Amount"] > 0]
        .groupby("month")["Subscriber ID"]
        .nunique()
        .reindex(MONTHS, fill_value=0)
    )

    for m in MONTHS:
        t = monthly_total[m]
        a = monthly_avg[m]
        c = monthly_count[m]
        print(f"    {m}  total Rs.{t:>10,.0f}  avg Rs.{a:>7,.1f}  subs_with_dues {c}")

    june_total = monthly_total.get("Jun", 0)
    print(f"\n  total outstanding (Jun): Rs.{june_total:,.0f}")

    # by plan in june
    june_df = df[df["month"] == "Jun"]
    for p, g in june_df.groupby("Plan Name"):
        print(f"    {p:15s}  Rs.{g['Outstanding Amount'].sum():>10,.0f}")

    # --- chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.fill_between(MONTHS, monthly_total.values, alpha=0.3, color="#e74c3c")
    ax1.plot(MONTHS, monthly_total.values, "o-", color="#e74c3c", lw=2.5, ms=8)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Total Outstanding (Rs.)")
    ax1.set_title("Total Outstanding Over Time", fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1000:.0f}K"))
    for i, v in enumerate(monthly_total.values):
        ax1.text(i, v + 1500, f"Rs.{v:,.0f}", ha="center", fontsize=8, fontweight="bold")

    ax2b = ax2.twinx()
    ax2.bar(MONTHS, monthly_count.values, color="#3498db", alpha=0.7, label="# subs with dues")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Subs with dues", color="#3498db")
    ax2.tick_params(axis="y", labelcolor="#3498db")

    ax2b.plot(MONTHS, monthly_avg.values, "o-", color="#e74c3c", lw=2.5, ms=8, label="Avg outstanding")
    ax2b.set_ylabel("Avg Outstanding (Rs.)", color="#e74c3c")
    ax2b.tick_params(axis="y", labelcolor="#e74c3c")

    ax2.set_title("Dues: subscriber count & avg amount", fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right")

    fig.tight_layout()
    save(fig, "fig5_outstanding.png")

    return monthly_total


 
# 7) heatmap: active rate by plan x month
 
def plot_heatmap(df):
    hr()
    print(" ACTIVE RATE HEATMAP  (plan x month)")
    hr()

    tbl = df.pivot_table(
        index="Plan Name", columns="month",
        values="Payment Status",
        aggfunc=lambda x: (x == "Active").sum() / len(x) * 100,
    ).reindex(columns=MONTHS)

    print(tbl.to_string(float_format="{:.1f}".format))

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(tbl, annot=True, fmt=".1f", cmap="RdYlGn", vmin=30, vmax=80,
                linewidths=2, linecolor="white", ax=ax,
                cbar_kws={"label": "Active Rate (%)", "shrink": 0.8})
    ax.set_title("Active Payment Rate (%)  -- Plan x Month", fontweight="bold", pad=15)
    ax.set_ylabel("")
    ax.set_xlabel("")
    fig.tight_layout()
    save(fig, "fig6_payment_heatmap.png")

    return tbl


 
# 8) LCO comparison (if >1 LCO)
 
def analyse_lco(df):
    hr()
    print(" LCO PERFORMANCE")
    hr()

    stats = df.groupby("LCO Code").agg(
        subs=("Subscriber ID", "nunique"),
        active_pct=("Payment Status", lambda x: (x == "Active").sum() / len(x) * 100),
        revenue=("Amount", lambda x: x[df.loc[x.index, "Payment Status"] == "Active"].sum()),
        outstanding=("Outstanding Amount", "sum"),
    ).sort_values("active_pct", ascending=False)

    n_lco = len(stats)
    print(f"  {n_lco} LCO(s) found")

    hdr = f"  {'Code':15s} {'Subs':>6s} {'Active%':>8s} {'Revenue':>12s} {'Outstanding':>12s}"
    print(hdr)
    print("  " + "-" * len(hdr.strip()))
    for idx, r in stats.head(10).iterrows():
        print(f"  {idx:15s} {r['subs']:>6.0f} {r['active_pct']:>7.1f}% Rs.{r['revenue']:>10,.0f} Rs.{r['outstanding']:>10,.0f}")

    if n_lco <= 1:
        print("  (only 1 LCO -- skipping comparison chart)")
        return stats

    # --- chart (only if multiple LCOs) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    top = stats.head(10)
    clrs = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top)))
    ax1.barh(top.index, top["active_pct"], color=clrs, edgecolor="white")
    ax1.set_xlabel("Active Payment Rate (%)")
    ax1.set_title("Top 10 LCOs by Active Rate", fontweight="bold")
    ax1.invert_yaxis()
    for i, (idx, r) in enumerate(top.iterrows()):
        ax1.text(r["active_pct"] + 0.3, i, f'{r["active_pct"]:.1f}%', va="center", fontsize=9)

    ax2.scatter(stats["subs"], stats["active_pct"],
                s=stats["outstanding"] / 100 + 50,
                c=stats["active_pct"], cmap="RdYlGn", alpha=0.7, edgecolor="grey")
    ax2.set_xlabel("# Subscribers")
    ax2.set_ylabel("Active Rate (%)")
    ax2.set_title("LCO scatter\n(bubble = outstanding)", fontweight="bold")

    fig.tight_layout()
    save(fig, "fig7_lco_performance.png")

    return stats



# 9) payment timing / delay

def analyse_payment_timing(df):
    hr()
    print(" PAYMENT TIMING ANALYSIS")
    hr()

    delay = df["pay_lead_days"]

    by_status = df.groupby("Payment Status")["pay_lead_days"].agg(["mean", "median", "std"])
    print("  avg lead time by status (days before billing):")
    print(f"  {'Status':12s}  {'Mean':>8s}  {'Median':>8s}  {'Std':>8s}")
    for s, r in by_status.iterrows():
        print(f"  {s:12s}  {r['mean']:>7.1f}d  {r['median']:>7.1f}d  {r['std']:>7.1f}d")

    by_plan = df.groupby("Plan Name")["pay_lead_days"].mean()
    print("\n  avg lead time by plan:")
    for p, d in by_plan.items():
        print(f"    {p:15s}  {d:.1f} days")

    # --- chart ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for s in ["Active", "Pending", "Missed", "Cancelled"]:
        subset = df[df["Payment Status"] == s]["pay_lead_days"].dropna()
        if len(subset):
            ax1.hist(subset, bins=30, alpha=0.5, label=s, color=STATUS_CLR.get(s, "#aaa"))
    ax1.set_xlabel("Days before billing period")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Payment Timing Distribution", fontweight="bold")
    ax1.legend()
    ax1.axvline(x=0, color="black", ls="--", alpha=0.5)

    plans = sorted(df["Plan Name"].unique())
    bpdata = [df[df["Plan Name"] == p]["pay_lead_days"].dropna() for p in plans]
    bp = ax2.boxplot(bpdata, labels=plans, patch_artist=True)
    for patch, p in zip(bp["boxes"], plans):
        patch.set_facecolor(PLAN_CLR.get(p, "#95a5a6"))
        patch.set_alpha(0.6)
    ax2.set_xlabel("Plan")
    ax2.set_ylabel("Days before billing")
    ax2.set_title("Payment Timing by Plan", fontweight="bold")
    ax2.axhline(y=0, color="black", ls="--", alpha=0.5)

    fig.tight_layout()
    save(fig, "fig8_payment_delay.png")


# 10) subscriber segmentation

def segment_subscribers(df):
    hr()
    print(" SUBSCRIBER LOYALTY SEGMENTS")
    hr()

    agg = df.groupby("Subscriber ID").agg(
        plan=("Plan Name", "first"),
        amount=("Amount", "first"),
        active_months=("Payment Status", lambda x: (x == "Active").sum()),
        missed=("Payment Status", lambda x: (x == "Missed").sum()),
        cancelled=("Payment Status", lambda x: (x == "Cancelled").sum()),
        pending=("Payment Status", lambda x: (x == "Pending").sum()),
        total_outstanding=("Outstanding Amount", "sum"),
        avg_lead=("pay_lead_days", "mean"),
    ).reset_index()

    def _seg(row):
        a = row["active_months"]
        if a >= 5:
            return "Loyal (5-6 Active)"
        elif a >= 3:
            return "Regular (3-4 Active)"
        elif a >= 1:
            return "At Risk (1-2 Active)"
        return "Dormant (0 Active)"

    agg["segment"] = agg.apply(_seg, axis=1)

    seg_order = ["Loyal (5-6 Active)", "Regular (3-4 Active)",
                 "At Risk (1-2 Active)", "Dormant (0 Active)"]
    seg_cnt = agg["segment"].value_counts().reindex(seg_order, fill_value=0)

    for seg, cnt in seg_cnt.items():
        avg_o = agg[agg["segment"] == seg]["total_outstanding"].mean()
        print(f"    {seg:25s}  {cnt:4d}  ({pct(cnt, seg_cnt.sum()):.1f}%)  avg outstanding Rs.{avg_o:,.0f}")

    # --- chart ---
    seg_clr = {
        "Loyal (5-6 Active)": "#2ecc71",
        "Regular (3-4 Active)": "#3498db",
        "At Risk (1-2 Active)": "#f39c12",
        "Dormant (0 Active)": "#e74c3c",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = [seg_clr.get(s, "#95a5a6") for s in seg_cnt.index]
    short_labels = [s.split("(")[0].strip() for s in seg_cnt.index]

    brs = ax1.bar(range(len(seg_cnt)), seg_cnt.values, color=colors, edgecolor="white", lw=1.5)
    ax1.set_xticks(range(len(seg_cnt)))
    ax1.set_xticklabels(short_labels, rotation=15)
    ax1.set_ylabel("# Subscribers")
    ax1.set_title("Loyalty Segments", fontweight="bold")
    for b, v in zip(brs, seg_cnt.values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 5,
                 f"{v}\n({pct(v, seg_cnt.sum()):.1f}%)", ha="center", fontsize=9, fontweight="bold")

    # box plot: outstanding by segment
    bp_data = [agg[agg["segment"] == s]["total_outstanding"].dropna() for s in seg_order]
    bp = ax2.boxplot(bp_data, labels=short_labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax2.set_ylabel("Total Outstanding (Rs.)")
    ax2.set_title("Outstanding by Segment", fontweight="bold")
    ax2.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    save(fig, "fig9_segmentation.png")

    return agg, seg_cnt


# 11) dashboard -- everything on one page

def build_dashboard(df, rev, coll_rate, cross, cross_pct, rdist,
                    outstanding, plan_subs, active_tbl, seg_cnt):
    hr()
    print(" BUILDING DASHBOARD...")
    hr()

    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

    status_order = ["Active", "Pending", "Missed", "Cancelled"]

    # A - revenue
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(MONTHS, rev.values, color="#2ecc71", alpha=0.85, edgecolor="white")
    ax.set_title("Monthly Revenue", fontweight="bold", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1000:.0f}K"))

    # B - plan pie
    ax = fig.add_subplot(gs[0, 1])
    ax.pie(plan_subs.values, labels=plan_subs.index, autopct="%1.0f%%",
           colors=[PLAN_CLR.get(p, "#95a5a6") for p in plan_subs.index],
           startangle=140, wedgeprops={"linewidth": 1.5, "edgecolor": "white"})
    ax.set_title("Plan Distribution", fontweight="bold", fontsize=11)

    # C - collection %
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(MONTHS, coll_rate.values, "o-", color="#e74c3c", lw=2.5, ms=8)
    ax.fill_between(MONTHS, coll_rate.values, alpha=0.15, color="#e74c3c")
    ax.set_title("Collection Rate (%)", fontweight="bold", fontsize=11)
    ax.set_ylim(40, 100)

    # D - stacked status
    ax = fig.add_subplot(gs[1, 0])
    bot = np.zeros(len(MONTHS))
    for s in status_order:
        if s in cross.columns:
            v = cross[s].values
            ax.bar(MONTHS, v, bottom=bot, label=s,
                   color=STATUS_CLR.get(s, "#aaa"), edgecolor="white", lw=0.3)
            bot += v
    ax.set_title("Status Breakdown", fontweight="bold", fontsize=11)
    ax.legend(fontsize=7, loc="upper right")

    # E - churn pie
    rclr = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c", "Critical": "#8e44ad"}
    ax = fig.add_subplot(gs[1, 1])
    ax.pie(rdist.values, labels=rdist.index, autopct="%1.0f%%",
           colors=[rclr[r] for r in rdist.index],
           startangle=140, wedgeprops={"linewidth": 1.5, "edgecolor": "white"})
    ax.set_title("Churn Risk", fontweight="bold", fontsize=11)

    # F - outstanding
    ax = fig.add_subplot(gs[1, 2])
    ax.fill_between(MONTHS, outstanding.values, alpha=0.3, color="#e74c3c")
    ax.plot(MONTHS, outstanding.values, "o-", color="#e74c3c", lw=2.5, ms=6)
    ax.set_title("Outstanding (Rs.)", fontweight="bold", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs.{x/1000:.0f}K"))

    # G - heatmap
    ax = fig.add_subplot(gs[2, :2])
    sns.heatmap(active_tbl, annot=True, fmt=".1f", cmap="RdYlGn", vmin=30, vmax=80,
                linewidths=1.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Active %", "shrink": 0.7})
    ax.set_title("Active Rate Heatmap", fontweight="bold", fontsize=11)

    # H - segments
    seg_clr = {"Loyal (5-6 Active)": "#2ecc71", "Regular (3-4 Active)": "#3498db",
               "At Risk (1-2 Active)": "#f39c12", "Dormant (0 Active)": "#e74c3c"}
    colors = [seg_clr.get(s, "#95a5a6") for s in seg_cnt.index]
    ax = fig.add_subplot(gs[2, 2])
    ax.barh(range(len(seg_cnt)), seg_cnt.values, color=colors, edgecolor="white", lw=1.5)
    ax.set_yticks(range(len(seg_cnt)))
    ax.set_yticklabels([s.split("(")[0].strip() for s in seg_cnt.index], fontsize=9)
    ax.set_title("Loyalty Segments", fontweight="bold", fontsize=11)
    ax.invert_yaxis()

    fig.suptitle("CABLE TV SUBSCRIBER ANALYTICS DASHBOARD\n"
                 "1000 Subscribers | Jan-Jun 2025 | TN Region",
                 fontsize=16, fontweight="bold", y=1.01)
    save(fig, "fig10_dashboard.png")


 
# 12) print summary / recommendations
 
def print_recommendations(coll_rate, possible, rev, high_risk_n, risk_revenue,
                          loyal_pct, at_risk_pct):
    hr("=")
    print(" FINDINGS & RECOMMENDATIONS")
    hr("=")

    print(f"""
  1. COLLECTION EFFICIENCY
     - Avg collection rate: {coll_rate.mean():.1f}%
     - 6-month revenue: Rs.{rev.sum():,.0f}
     - Every 1% improvement ~ Rs.{possible.mean() * 0.01:,.0f}/month extra
     -> Action: automated SMS/WhatsApp reminders 3 days before billing

  2. PLAN ECONOMICS
     - Premium HD (Rs.300) drives most revenue
     - Basic SD (Rs.100) has most subs but lowest revenue
     -> Action: upgrade incentives (Basic SD -> Basic HD), first-month discount

  3. CHURN RISK
     - {high_risk_n} subscribers at high/critical risk
     - Revenue at risk: Rs.{risk_revenue:,.0f}/month
     -> Action: targeted retention -- loyalty discounts, flexible payment plans

  4. PAYMENT BEHAVIOUR
     - Most subs pay 15-25 days early
     - Shorter lead time correlates with missed payments
     -> Action: offer quarterly plans with 5-10% discount

  5. LOYALTY
     - {loyal_pct:.1f}% loyal (5-6 months active)
     - {at_risk_pct:.1f}% at risk (1-2 months active)
     -> Action: referral bonuses for loyal; dedicated LCO follow-up for at-risk
""")


 
# main
 
def main():
    df = load_data()
    print_overview(df)

    rev, possible, coll_rate = analyse_revenue(df)
    plan_subs, _ = analyse_plans(df)
    cross, cross_pct = analyse_status_trends(df)
    scores, bad_ids, rdist = analyse_churn(df)
    outstanding = analyse_outstanding(df)
    active_tbl = plot_heatmap(df)
    analyse_lco(df)
    analyse_payment_timing(df)
    sub_agg, seg_cnt = segment_subscribers(df)

    build_dashboard(df, rev, coll_rate, cross, cross_pct, rdist,
                    outstanding, plan_subs, active_tbl, seg_cnt)

    # final summary
    high_risk_n = len(bad_ids)
    risk_rev = df[(df["Subscriber ID"].isin(bad_ids)) & (df["month_num"] == 6)]["Amount"].sum()
    loyal_pct = pct(seg_cnt.get("Loyal (5-6 Active)", 0), seg_cnt.sum())
    atrisk_pct = pct(seg_cnt.get("At Risk (1-2 Active)", 0), seg_cnt.sum())

    print_recommendations(coll_rate, possible, rev, high_risk_n, risk_rev,
                          loyal_pct, atrisk_pct)

    hr("=")
    print(" DONE -- all figures saved to:", OUT)
    hr("=")
    print()
    print("  fig1_revenue_collection.png")
    print("  fig2_plan_popularity.png")
    print("  fig3_payment_status_trends.png")
    print("  fig4_churn_risk.png")
    print("  fig5_outstanding.png")
    print("  fig6_payment_heatmap.png")
    print("  fig7_lco_performance.png  (if >1 LCO)")
    print("  fig8_payment_delay.png")
    print("  fig9_segmentation.png")
    print("  fig10_dashboard.png")
    print()


if __name__ == "__main__":
    main()

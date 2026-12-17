#!/usr/bin/env python3
"""알약 객체 탐지 대회(ai-16-object-detection) Matplotlib 시각화 보고서 차트 생성기.

사용법 (Mac):
  MPLCONFIGDIR=/tmp/mpl /opt/homebrew/bin/python3.12 generate_report_charts.py

사용법 (Ubuntu):
  .venv/bin/python generate_report_charts.py

20시경 cascade_rcnn 60ep 완료 및 최종 WBF 제출 후,
아래 'DATA CONFIG' 블록의 숫자만 업데이트하고 재실행하면 모든 차트가 최신화됩니다.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# ==============================================================================
# DATA CONFIG (cascade_rcnn 완료 후 여기 숫자만 업데이트하고 재실행)
# ==============================================================================
CASCADE_STATUS_TAG = "ep 20 진행 중"  # 완료 시 "60ep 최종" 으로 변경
CASCADE_FINAL_METRICS = {
    "map75_95": 0.994136,
    "ap95": 0.9740,
    "below95": 21,
    "mean_iou": 0.97917,
    "test_boxes": None,         # 완료 후 정수 기입 (예: 3500)
    "infer_ms": None,           # 완료 후 ms/img 기입 (예: 68.5)
}
FRCNN_V2_INFER_MS = None        # 측정 후 ms/img 기입 (예: 45.2)

OUT_DIR = Path(__file__).resolve().parent / "report_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_style():
    candidates = [
        "AppleGothic",
        "Apple SD Gothic Neo",
        "NanumGothic",
        "Malgun Gothic",
        "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFAFC"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.7
    print(f"[Font] Selected: {chosen}")


def chart_01_single_models():
    models = [
        f"cascade_rcnn\n({CASCADE_STATUS_TAG})",
        "yolo11m_clean\n(YOLO 1위)",
        "frcnn_v2\n(1-Stage RoI)",
        "yolo11l\n(AP95 과회귀)",
        "yolo26s\n(안정적 AP95)",
        "yolo26n\n(베이스라인)",
        "yolo11s\n(경량 YOLO)",
    ]
    map75_95 = [
        CASCADE_FINAL_METRICS["map75_95"],
        0.993687,
        0.991823,
        0.991567,
        0.991538,
        0.991219,
        0.990667,
    ]
    below95 = [
        CASCADE_FINAL_METRICS["below95"],
        24,
        28,
        31,
        25,
        33,
        28,
    ]
    colors = ["#2563EB", "#0D9488", "#7C3AED", "#EF4444", "#64748B", "#94A3B8", "#94A3B8"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle(
        "단일 모델 성능 비교 (datasets_v4, Val 326장 / 1,214개 객체, 976×1280 원본)",
        fontsize=14, fontweight="bold", color="#0F172A", y=0.98
    )

    y = np.arange(len(models))

    # Left: Val mAP75-95
    bars1 = ax1.barh(y, map75_95, color=colors, height=0.62, edgecolor="none", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.invert_yaxis()
    ax1.set_xlim(0.9895, 0.9953)
    ax1.set_xlabel("Val mAP75–95 (공식 평가 지표)", fontsize=10.5, fontweight="bold", color="#334155")
    ax1.set_title("① 공식 지표 Val mAP75–95 (높을수록 우수)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, val in zip(bars1, map75_95):
        ax1.text(
            val + 0.00008, bar.get_y() + bar.get_height() / 2,
            f"{val:.6f}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#0F172A"
        )

    # Right: IoU < 0.95 실패 수
    bars2 = ax2.barh(y, below95, color=colors, height=0.62, alpha=0.88, edgecolor="none", zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(models))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 39)
    ax2.set_xlabel("AP95 실패 객체 수 (IoU < 0.95, 총 1,214개 중)", fontsize=10.5, fontweight="bold", color="#334155")
    ax2.set_title("② AP95 경계 실패 객체 수 (낮을수록 우수)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, val in zip(bars2, below95):
        ax2.text(
            val + 0.6, bar.get_y() + bar.get_height() / 2,
            f"{val}개", va="center", ha="left", fontsize=9.8, fontweight="bold", color="#0F172A"
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "01_single_model_comparison.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[Saved] {out}")


def chart_02_error_analysis():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle(
        "오류 원인 정밀 진단: 감점 90%+는 AP95 구간 1~3px 오차 및 대형 객체 과회귀",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98
    )

    # Left: IoU 구간별 성능 (AP50 ~ AP95)
    iou_labels = ["AP50", "AP60", "AP70", "AP80", "AP85", "AP90", "AP95"]
    m11_scores = [1.0000, 1.0000, 1.0000, 1.0000, 0.99807, 0.99731, 0.97296]
    l11_scores = [1.0000, 1.0000, 1.0000, 1.0000, 0.99899, 0.99899, 0.95985]
    x = np.arange(len(iou_labels))

    ax1.plot(x, m11_scores, marker="o", linewidth=2.6, markersize=7, color="#0D9488", label="yolo11m_clean (균형점)")
    ax1.plot(x, l11_scores, marker="s", linewidth=2.6, markersize=7, color="#EF4444", linestyle="--", label="yolo11l (box=10, dfl=2.2 과회귀)")
    ax1.axvspan(5.6, 6.4, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.annotate(
        "감점 90%+ 집중 구간\n(1~3px 경계 이탈)",
        xy=(6, 0.966), xytext=(3.6, 0.963),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
        fontsize=9.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5")
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(iou_labels, fontsize=10, fontweight="bold")
    ax1.set_ylim(0.952, 1.005)
    ax1.set_ylabel("AP 점수", fontsize=10.5, fontweight="bold", color="#334155")
    ax1.set_title("① IoU 구간별 점수 추이 (AP50~AP80 = 1.0000 완벽)", fontsize=11.2, fontweight="bold", pad=10)
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower left", fontsize=9.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: 객체 크기별 AP95 실패 분포
    sizes = ["대형 (≥256px)\n전체 471개", "중형 (128~256px)\n전체 741개", "소형 (64~128px)\n전체 2개"]
    m11_fail = [8, 16, 0]
    l11_fail = [14, 17, 0]
    xs = np.arange(len(sizes))
    w = 0.34

    b1 = ax2.bar(xs - w / 2, m11_fail, width=w, color="#0D9488", label="yolo11m_clean (총 24개)", zorder=3)
    b2 = ax2.bar(xs + w / 2, l11_fail, width=w, color="#EF4444", label="yolo11l (총 31개)", zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h}개", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#0F766E")
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h}개", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#B91C1C")

    ax2.annotate(
        "추가 실패 7개 중\n6개(86%)가 대형 집중!",
        xy=(0 + w / 2 + 0.05, 15.8), xytext=(0.45, 19.6),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
        fontsize=9.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5")
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(sizes, fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 23)
    ax2.set_ylabel("AP95 실패 객체 수 (IoU < 0.95)", fontsize=10.5, fontweight="bold", color="#334155")
    ax2.set_title("② 객체 크기별 AP95 실패 분포 (대형 캡슐 과회귀)", fontsize=11.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "02_error_analysis_and_size.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[Saved] {out}")


def chart_03_cascade_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9))
    fig.suptitle(
        f"동일 백본(ResNet50-FPN-v2) RoIHead 구조 변형 비교: 1-Stage vs 3-Stage Cascade ({CASCADE_STATUS_TAG})",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=0.98
    )

    labels = ["Faster R-CNN v2\n(기존 1-Stage RoI)", f"Cascade R-CNN\n(3-Stage 개조,\n{CASCADE_STATUS_TAG})"]
    colors = ["#7C3AED", "#2563EB"]

    # Panel 1: Val mAP75-95
    vals1 = [0.991823, CASCADE_FINAL_METRICS["map75_95"]]
    b1 = axes[0].bar(labels, vals1, color=colors, width=0.52, zorder=3)
    axes[0].set_ylim(0.9900, 0.9952)
    axes[0].set_title("① Val mAP75–95 (공식 지표)", fontsize=11, fontweight="bold", pad=10)
    axes[0].grid(axis="y", zorder=0)
    for bar, v in zip(b1, vals1):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.00012, f"{v:.6f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    diff1 = vals1[1] - vals1[0]
    axes[0].text(0.5, 0.99465, f"▲ +{diff1:.6f} 상승", ha="center", fontsize=10, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    # Panel 2: Val AP95 & 실패 수
    vals2 = [28, CASCADE_FINAL_METRICS["below95"]]
    b2 = axes[1].bar(labels, vals2, color=colors, width=0.52, zorder=3)
    axes[1].set_ylim(0, 35)
    axes[1].set_title("② AP95 실패 객체 수 (낮을수록 우수)", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(axis="y", zorder=0)
    for bar, v in zip(b2, vals2):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v}개", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    diff2 = vals2[0] - vals2[1]
    axes[1].text(0.5, 31.2, f"▼ -{diff2}개 감축 (-{diff2/vals2[0]*100:.1f}%)", ha="center", fontsize=10, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    # Panel 3: 평균 IoU
    vals3 = [0.97869, CASCADE_FINAL_METRICS["mean_iou"]]
    b3 = axes[2].bar(labels, vals3, color=colors, width=0.52, zorder=3)
    axes[2].set_ylim(0.9778, 0.9798)
    axes[2].set_title("③ Val 평균 IoU (경계 밀착도)", fontsize=11, fontweight="bold", pad=10)
    axes[2].grid(axis="y", zorder=0)
    for bar, v in zip(b3, vals3):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.00005, f"{v:.5f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    diff3 = vals3[1] - vals3[0]
    axes[2].text(0.5, 0.97955, f"▲ +{diff3:.5f} (단일 역대 1위)", ha="center", fontsize=9.8, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.3)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "03_architecture_ablation_cascade.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[Saved] {out}")


def chart_04_wbf_val_vs_lb():
    stages = [
        "1차 구 YOLO\n(26n:26s:11s)",
        "2차 순정 YOLO\n(26s:11s:11m)",
        "3차 이종 3모델\n(+frcnn_v2)",
        "4차 이종 4모델\n(+11l+frcnn_v2)",
    ]
    val_scores = [0.995867, 0.996068, 0.996096, 0.996371]
    lb_scores = [0.99832, np.nan, 0.99828, 0.99765]
    test_boxes = [6144, 4216, 14519, 15177]  # 1차 max 참고치, 2차 실측, 3차 frcnn_v2 유입 기준, 4차 실측
    box_labels = ["정상 범위\n(~4~6천개)", "4,216개\n(깔끔)", "~14.5천개+\n(노이즈 유입)", "15,177개\n(약 4배 폭증!)"]
    x = np.arange(len(stages))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle(
        "WBF 앙상블 진화 분석: 왜 4차에서 Val은 역대 최고인데 Kaggle LB가 하락했는가?",
        fontsize=13.3, fontweight="bold", color="#0F172A", y=0.98
    )

    # Left: Dual-axis Val vs LB
    l1 = ax1.plot(x, val_scores, marker="o", linewidth=2.8, markersize=8, color="#2563EB", label="Val mAP75–95 (326장)")
    ax1.set_ylabel("Val mAP75–95", fontsize=10.5, fontweight="bold", color="#2563EB")
    ax1.set_ylim(0.9954, 0.9968)
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=9.2, fontweight="bold")
    ax1.set_xlim(-0.35, 3.38)
    ax1.grid(True, zorder=0)

    for xi, v in zip(x, val_scores):
        ax1.text(xi, v + 0.00006, f"{v:.6f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1D4ED8")

    ax1_r = ax1.twinx()
    valid_x = [0, 2, 3]
    valid_lb = [0.99832, 0.99828, 0.99765]
    l2 = ax1_r.plot(valid_x, valid_lb, marker="D", linewidth=2.8, markersize=8, color="#DC2626", linestyle="--", label="Kaggle LB (Test 842장)")
    ax1_r.set_ylabel("Kaggle LB 점수", fontsize=10.5, fontweight="bold", color="#DC2626")
    ax1_r.set_ylim(0.9973, 0.9987)
    ax1_r.tick_params(axis="y", labelcolor="#DC2626")

    for xi, v in zip(valid_x, valid_lb):
        offset = -0.00010 if xi == 3 else 0.00006
        va = "top" if xi == 3 else "bottom"
        ax1_r.text(xi, v + offset, f"LB {v:.5f}", ha="center", va=va, fontsize=9.2, fontweight="bold", color="#B91C1C")

    ax1_r.annotate(
        "Val ↑ / LB ↓ 역전!\n(노이즈 박스 + 11l 혼입\n+ Val 가중치 과적합)",
        xy=(3, 0.99765), xytext=(1.55, 0.99755),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.6),
        fontsize=9, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FCA5A5")
    )
    ax1.text(1, 0.99560, "2차 미제출\n(AP95 최고 0.9861)", ha="center", fontsize=8.5, color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4"))

    lines = l1 + l2
    labels_leg = [line.get_label() for line in lines]
    ax1.legend(lines, labels_leg, loc="upper left", fontsize=9.2, frameon=True)
    ax1.set_title("① Val mAP75–95 vs Kaggle LB 추이", fontsize=11.2, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)

    # Right: Test 예측 박스 수 비교
    bar_colors = ["#94A3B8", "#0D9488", "#F59E0B", "#EF4444"]
    bars = ax2.bar(x, test_boxes, color=bar_colors, width=0.56, zorder=3)
    ax2.axhline(3300, color="#0D9488", linestyle=":", linewidth=1.4, label="정상 Test 알약 수 추정 (~3,300개)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1차\n구 YOLO", "2차\n순정 YOLO", "3차\n+frcnn_v2", "4차\n+11l+frcnn_v2"], fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 18500)
    ax2.set_ylabel("Test 842장 총 예측 박스 수", fontsize=10.5, fontweight="bold", color="#334155")
    ax2.set_title("② Test 예측 박스 수 폭증 (저신뢰 오탐 노이즈)", fontsize=11.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, lbl in zip(bars, box_labels):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 350, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "04_wbf_evolution_val_vs_lb.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    setup_style()
    chart_01_single_models()
    chart_02_error_analysis()
    chart_03_cascade_ablation()
    chart_04_wbf_val_vs_lb()
    print(f"\n[Done] All charts saved to: {OUT_DIR}")

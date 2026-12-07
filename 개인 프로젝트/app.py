"""Planar Inductor Designer - web UI.

    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from inductor_designer.config import FREQUENCIES_MHZ, REPORT_DIR  # noqa: E402
from inductor_designer.data import load_dataset  # noqa: E402
from inductor_designer.designer import Designer, Spec  # noqa: E402
from inductor_designer.forward_model import DEFAULT_MODEL_PATH, ForwardModel  # noqa: E402
from inductor_designer.geometry import min_clearance, spiral_svg, trace_length  # noqa: E402

st.set_page_config(page_title="Planar Inductor Designer", page_icon="🌀", layout="wide")

ACCENT = "#2a6fdb"
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1280px;}
      h1, h2, h3 {letter-spacing: -0.01em;}
      .kpi {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 16px;}
      .kpi .label {font-size: .8rem; opacity: .7; margin-bottom: 2px;}
      .kpi .value {font-size: 1.55rem; font-weight: 650; font-variant-numeric: tabular-nums;}
      .kpi .sub {font-size: .8rem; opacity: .65;}
      .pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
             background: rgba(42,111,219,.12); color: #2a6fdb; margin-right: 6px;}
      .muted {opacity: .7; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="모델과 데이터를 불러오는 중…")
def get_designer() -> Designer:
    data = load_dataset()
    if DEFAULT_MODEL_PATH.exists():
        model = ForwardModel.load(DEFAULT_MODEL_PATH)
    else:  # first launch: train (about a minute)
        model = ForwardModel().fit(data)
        model.save(DEFAULT_MODEL_PATH)
    return Designer(model, data)


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


designer = get_designer()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("설계 사양")
    freq = st.slider("동작 주파수 (MHz)", min_value=int(min(FREQUENCIES_MHZ)), max_value=int(max(FREQUENCIES_MHZ)),
                     value=700, step=10,
                     help="ADS 시뮬레이션은 100 MHz 간격입니다. 그 사이 주파수는 LC 공진 모델로 보간합니다.")
    interpolated = not designer.is_simulated(freq)
    if interpolated:
        st.caption("ℹ️ 시뮬레이션되지 않은 주파수 — 인접 주파수로부터 보간")
    L_target = st.number_input("목표 인덕턴스 L (nH)", min_value=1.0, max_value=2000.0, value=40.0, step=1.0)
    q_mode_label = st.radio("Q 조건", ["최소 Q 이상", "목표 Q 근접"], horizontal=True)
    Q_target = st.number_input("목표 품질계수 Q", min_value=1.0, max_value=200.0, value=70.0, step=1.0)
    with st.expander("허용 오차 · 옵션", expanded=False):
        L_tol = st.slider("L 허용 오차 (±%)", 1, 20, 5) / 100
        Q_tol = st.slider("Q 허용 오차 (±%) · 근접 모드", 1, 30, 10) / 100
        L_margin = st.slider("L 안전 마진 (%)", 0.0, 5.0, 2.5, 0.5,
                             help="예측 L이 허용오차 경계보다 이만큼 안쪽이어야 후보로 인정합니다. "
                                  "검증 데이터에서 L 예측 오차의 95%가 약 2.5% 이내입니다.") / 100
        Q_margin = st.slider("Q 안전 마진 (%)", 0.0, 5.0, 2.0, 0.5,
                             help="Q 예측 오차의 95%가 약 2% 이내입니다.") / 100
        srf_label = st.select_slider(
            "자기공진 여유 (L 상승 허용치)", options=["1.1× (보수적)", "1.3× (기본)", "1.5×", "2.0×", "제한 없음"],
            value="1.3× (기본)",
            help="동작 주파수의 L이 같은 형상의 100 MHz L보다 몇 배까지 커져도 되는지. "
                 "자기공진(SRF)에 가까울수록 겉보기 L이 부풀고 공정 편차에 극도로 민감해집니다. "
                 "1.3× ≈ f ≤ 0.48·f_SRF.")
        top_k = st.slider("표시할 후보 수", 5, 50, 15)
    max_ratio = None if srf_label == "제한 없음" else float(srf_label.split("×")[0])
    st.caption("최적화 목표: 사양을 만족하는 설계 중 **면적 L1×L2 최소**")

spec = Spec(freq_mhz=float(freq), L_nH=L_target, Q=Q_target, L_tol=L_tol,
            Q_mode="min" if q_mode_label.startswith("최소") else "match", Q_tol=Q_tol,
            L_margin=L_margin, Q_margin=Q_margin, max_l_ratio=max_ratio)

# ------------------------------------------------------------------ header
st.title("Planar Spiral Inductor Designer")
st.markdown(
    f'<span class="pill">PCB 사각 나선 인덕터</span><span class="pill">{freq} MHz</span>'
    + ('<span class="pill">주파수 보간</span>' if interpolated else "")
    + f'<span class="pill">ADS 시뮬레이션 25만 건 학습</span>'
    '<p class="muted">목표 L·Q를 입력하면 사양을 만족하는 가장 작은 인덕터 형상(N, L1, L2, W, S)을 찾아줍니다.</p>',
    unsafe_allow_html=True,
)

with st.spinner(f"{freq} MHz 설계 공간 계산 중… (주파수당 최초 1회)"):
    results = designer.design(spec, top_k=top_k)
    verified = designer.verified(spec, top_k=top_k)
    rng = designer.achievable_range(freq, max_ratio)

if results.empty and verified.empty:
    st.error("사양을 만족하는 설계를 찾지 못했습니다.")
    st.markdown(
        f"- {freq} MHz에서 탐색 범위가 만들 수 있는 범위: **L {rng['L_min']:.1f} ~ {rng['L_max']:.0f} nH**, "
        f"**Q {rng['Q_min']:.1f} ~ {rng['Q_max']:.1f}**\n"
        "- 허용 오차를 넓히거나, Q 조건을 낮추거나, 더 낮은 주파수를 선택해 보세요. "
        "높은 L은 고주파에서 자기공진에 가까워져 만들 수 없는 경우가 많습니다(‘자기공진 여유’ 옵션 참고). "
        "‘설계 공간’ 탭에서 가능한 L–Q 영역을 확인할 수 있습니다."
    )
    best = None
else:
    # Prefer a real ADS result when it is at least as small as the model's pick.
    use_ads = bool(len(verified)) and (results.empty
                                       or round(float(verified["area"].iat[0]), 4) <= round(float(results["area"].iat[0]), 4))
    best = (verified if use_ads else results).iloc[0]
    source = "ADS 실측 설계" if use_ads else "모델 예측 설계"

# ------------------------------------------------------------------ best design
if best is not None:
    c = st.columns(4)
    word = "실측" if use_ads else "예측"
    kpi(c[0], "최소 면적", f"{best['area']:.2f} mm²", f"{best['L1']:g} × {best['L2']:g} mm · {source}")
    kpi(c[1], f"{word} 인덕턴스", f"{best['L']:.1f} nH", f"목표 대비 {best['L_err_%']:+.1f}%")
    kpi(c[2], f"{word} Q", f"{best['Q']:.1f}", f"목표 대비 {best['Q_err_%']:+.1f}%")
    kpi(c[3], "ADS 검증 설계", f"{len(verified)}{'+' if len(verified) == top_k else ''} 건",
        f"최소 {verified['area'].iloc[0]:.2f} mm²" if len(verified)
        else ("이 주파수는 시뮬레이션 없음" if interpolated else "데이터에 일치 설계 없음"))
    st.write("")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("추천 레이아웃")
        st.markdown(spiral_svg(best["N"], best["L1"], best["L2"], best["W"], best["S"], size_px=420),
                    unsafe_allow_html=True)
    with right:
        st.subheader("형상 파라미터")
        params = pd.DataFrame({
            "파라미터": ["턴 수 N", "가로 L1", "세로 L2", "선폭 W", "간격 S", "트레이스 길이", "공진 여유 f/f_SRF(추정)"],
            "값": [f"{best['N']:g} 회", f"{best['L1']:g} mm", f"{best['L2']:g} mm",
                   f"{best['W']:g} mm", f"{best['S']:g} mm",
                   f"{trace_length(best['N'], best['L1'], best['L2'], best['W'], best['S']):.1f} mm",
                   "알 수 없음" if pd.isna(best["f_over_srf"]) else f"≈ {best['f_over_srf']:.2f}"],
        })
        st.dataframe(params, hide_index=True, width="stretch")
        if use_ads:
            note = "근거: ADS로 실제 시뮬레이션된 결과입니다."
        elif interpolated:
            note = ("근거: 시뮬레이션되지 않은 주파수 — 인접 주파수 예측을 LC 공진 모델로 보간한 값입니다. "
                    "최종 설계 전 이 주파수에서 ADS 재검증이 필요합니다.")
        elif best["support_dist"] == 0:
            note = "근거: 시뮬레이션된 형상에 대한 모델 예측. 최종 설계 전 ADS 재검증을 권장합니다."
        else:
            note = "근거: 시뮬레이션 격자 사이 형상의 모델 예측(보간). 최종 설계 전 ADS 재검증을 권장합니다."
        st.markdown(f'<p class="muted">{note}</p>', unsafe_allow_html=True)
    gap = min_clearance(best["N"], best["L1"], best["L2"], best["W"], best["S"])
    if gap < best["S"] - 1e-9:
        left.caption(f"⚠ 그림은 개략도입니다. 소수 턴 수에서 이 그림의 최소 선간 간격은 {gap:.2f} mm로 S보다 좁습니다. "
                     "ADS 레이아웃의 실제 배선 규칙은 원본 자료로 확인되지 않았습니다.")

# ------------------------------------------------------------------ tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["추천 후보", "ADS 검증 설계", "설계 공간", "주파수 비교", "모델 신뢰도"])

fmt = {"L": "{:.1f}", "Q": "{:.1f}", "area": "{:.2f}", "L_err_%": "{:+.1f}", "Q_err_%": "{:+.1f}"}
rename = {"area": "면적(mm²)", "L": "L(nH)", "L_err_%": "L 오차(%)", "Q_err_%": "Q 오차(%)", "f_over_srf": "f/f_SRF"}
SHOW = ["N", "L1", "L2", "W", "S", "L", "Q", "area", "L_err_%", "Q_err_%", "f_over_srf"]

with tab1:
    if results.empty:
        st.info("후보 없음")
    else:
        show = results[SHOW]
        st.dataframe(show.rename(columns=rename), hide_index=True, width="stretch",
                     column_config={"L(nH)": st.column_config.NumberColumn(format="%.1f"),
                                    "Q": st.column_config.NumberColumn(format="%.1f"),
                                    "면적(mm²)": st.column_config.NumberColumn(format="%.2f"),
                                    "L 오차(%)": st.column_config.NumberColumn(format="%+.1f"),
                                    "Q 오차(%)": st.column_config.NumberColumn(format="%+.1f"),
                                    "f/f_SRF": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("CSV로 내보내기 (ADS 재검증용)", show.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"inductor_{freq}MHz_L{L_target:g}_Q{Q_target:g}.csv", mime="text/csv")

with tab2:
    st.caption("ADS로 실제 시뮬레이션된 데이터 중 사양을 만족하는 설계 (모델 예측 아님).")
    if interpolated:
        st.info(f"{freq} MHz는 시뮬레이션되지 않은 주파수라 ADS 검증 설계가 없습니다.")
    elif verified.empty:
        st.info("데이터셋에 사양을 직접 만족하는 설계가 없습니다. 모델 추천을 참고하세요.")
    else:
        st.dataframe(verified[SHOW].rename(columns=rename).round(2),
                     hide_index=True, width="stretch")

with tab3:
    cand = designer.candidates(freq)
    if max_ratio is not None:
        cand = cand[cand["L_ratio"] <= max_ratio]
    sample = cand.sample(min(len(cand), 15000), random_state=0)
    if sample.empty:
        st.info("이 조건에서 표시할 후보가 없습니다.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=sample["L"], y=sample["Q"], mode="markers",
            marker=dict(size=4, color=sample["area"], colorscale="Viridis", opacity=.55,
                        colorbar=dict(title="면적 mm²")),
            hovertemplate="L %{x:.1f} nH<br>Q %{y:.1f}<extra></extra>", name="후보 형상"))
        q_lo = Q_target if spec.Q_mode == "min" else Q_target * (1 - Q_tol)
        q_hi = sample["Q"].max() * 1.02 if spec.Q_mode == "min" else Q_target * (1 + Q_tol)
        q_hi = max(q_hi, q_lo * 1.02)   # keep the box upright when the target exceeds every candidate
        fig.add_shape(type="rect", x0=L_target * (1 - L_tol), x1=L_target * (1 + L_tol), y0=q_lo, y1=q_hi,
                      line=dict(color="#e4572e", width=2), fillcolor="rgba(228,87,46,.12)")
        if best is not None:
            fig.add_trace(go.Scatter(x=[best["L"]], y=[best["Q"]], mode="markers", name="추천",
                                     marker=dict(size=14, color="#e4572e", symbol="star", line=dict(color="white", width=1))))
        fig.update_layout(height=480, xaxis_type="log", xaxis_title="인덕턴스 L (nH, log)", yaxis_title="Q",
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
        st.caption("점 하나가 설계 후보 1개. 빨간 상자가 입력한 사양 영역입니다.")

with tab4:
    st.caption("같은 L·Q 사양을 주파수별로 설계했을 때 최소 면적(모델 추천과 ADS 실측 중 작은 쪽). "
               "(처음 실행 시 주파수당 수 초 소요)")
    if st.button("전체 주파수 비교 실행"):
        rows = []
        prog = st.progress(0.0)
        for i, f in enumerate(FREQUENCIES_MHZ):
            sp = Spec(float(f), L_target, Q_target, L_tol, spec.Q_mode, Q_tol, L_margin, Q_margin, max_ratio)
            opts = [t.iloc[0].to_dict() | {"출처": src}
                    for t, src in ((designer.design(sp, top_k=1), "모델"), (designer.verified(sp, top_k=1), "ADS"))
                    if len(t)]
            r = min(opts, key=lambda o: (round(o["area"], 4), o["출처"] != "ADS")) if opts else None
            rows.append({"주파수(MHz)": f, "최소 면적(mm²)": r["area"] if r else np.nan,
                         **{k: (r[k] if r else None) for k in ("N", "L1", "L2", "W", "S", "출처")}})
            prog.progress((i + 1) / len(FREQUENCIES_MHZ))
        comp = pd.DataFrame(rows)
        bar = go.Figure(go.Bar(x=comp["주파수(MHz)"].astype(str), y=comp["최소 면적(mm²)"], marker_color=ACCENT))
        bar.update_layout(height=320, yaxis_title="최소 면적 (mm²)", xaxis_title="MHz", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(bar, width="stretch")
        st.dataframe(comp, hide_index=True, width="stretch")

with tab5:
    acc = REPORT_DIR / "forward_model_accuracy.csv"
    bench = REPORT_DIR / "benchmark_summary.csv"
    st.markdown("**순방향 모델 정확도** — 학습에 쓰지 않은 형상(전체의 20%)에 대한 ADS 대비 오차")
    if acc.exists():
        st.dataframe(pd.read_csv(acc).round(2), hide_index=True, width="stretch")
    st.markdown("**기존 졸업작품 모델 대비 성능** — 사양(L, Q 모두 ±10%) 달성률")
    if bench.exists():
        b = pd.read_csv(bench)
        cols = {"freq_mhz": "주파수", "B_success_est_%": "기존 달성률(%, 추정)",
                "A_success_%": "개선 달성률(%, ADS 실측)", "B_area_vs_best": "기존 면적/최적",
                "A_area_vs_best": "개선 면적/최적"}
        st.dataframe(b[list(cols)].rename(columns=cols), hide_index=True, width="stretch")
    st.caption("평가 방법은 README와 scripts/evaluate.py 참고.")

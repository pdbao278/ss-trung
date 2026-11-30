from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.client import ApiClientError, DetectorApiClient  # noqa: E402

DEFAULT_API_URL = os.getenv("VIQP_API_URL", "http://127.0.0.1:8000")
DEFAULT_THRESHOLD = 0.4269


def fetch_backend_health(client: DetectorApiClient) -> tuple[dict[str, Any] | None, str | None]:
    """Kiểm tra trạng thái backend API."""
    try:
        return client.health(), None
    except ApiClientError as exc:
        return None, str(exc)


def _render_sidebar(default_url: str) -> tuple[DetectorApiClient, float]:
    st.sidebar.header("Kết nối Backend API")
    api_url = st.sidebar.text_input("FastAPI Base URL", value=default_url).strip() or default_url
    client = DetectorApiClient(base_url=api_url)

    health_data, error_msg = fetch_backend_health(client)
    default_threshold = DEFAULT_THRESHOLD

    if health_data is not None:
        st.sidebar.success("API Backend: Đang hoạt động")
        default_threshold = float(health_data.get("threshold", DEFAULT_THRESHOLD))
        st.sidebar.caption(f"Model: `{health_data.get('model_name', 'unknown')}`")
        st.sidebar.caption(f"Ngưỡng mặc định (τ*): `{default_threshold:.4f}`")
    else:
        st.sidebar.error("API Backend chưa sẵn sàng")
        st.sidebar.warning(
            f"{error_msg}\n\n"
            "Khởi chạy backend bằng lệnh:\n"
            "`uvicorn api.main:app --host 127.0.0.1 --port 8000`"
        )

    return client, default_threshold


def _render_check_pair_ui(client: DetectorApiClient, default_threshold: float) -> None:
    st.subheader("So sánh độ tương đồng giữa 2 câu hỏi")
    col1, col2 = st.columns(2)
    with col1:
        q1 = st.text_area(
            "Câu hỏi 1",
            placeholder="Ví dụ: Chưa đóng học phí thì đăng ký môn được không?",
            height=110,
            key="pair_q1",
        )
    with col2:
        q2 = st.text_area(
            "Câu hỏi 2",
            placeholder="Ví dụ: Đã đóng học phí thì có được đăng ký môn học không?",
            height=110,
            key="pair_q2",
        )

    threshold = st.slider(
        "Ngưỡng quyết định trùng lặp (τ)",
        min_value=0.0,
        max_value=1.0,
        value=float(min(max(default_threshold, 0.0), 1.0)),
        step=0.0001,
        format="%.4f",
        key="pair_threshold",
    )

    if st.button("Kiểm tra cặp câu hỏi", type="primary", key="btn_check_pair"):
        if not q1.strip() or not q2.strip():
            st.warning("Vui lòng nhập đầy đủ cả 2 câu hỏi.")
            return
        try:
            res = client.check_pair(q1, q2, threshold=threshold)
        except ApiClientError as exc:
            st.error(str(exc))
            return

        score = float(res["similarity_score"])
        is_dup = bool(res["is_duplicate"])
        latency_ms = float(res["latency_ms"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Xác suất trùng ý", f"{score:.4f}")
        m2.metric("Kết luận", "Trùng ý" if is_dup else "Khác ý")
        m3.metric("Độ trễ (Latency)", f"{latency_ms:.2f} ms")
        st.progress(min(max(score, 0.0), 1.0))

        if is_dup:
            st.success(f"Kết luận: Trùng ý (score {score:.4f} >= ngưỡng {threshold:.4f}).")
        else:
            st.info(f"Kết luận: Khác ý (score {score:.4f} < ngưỡng {threshold:.4f}).")


def main() -> None:
    """Chạy giao diện Streamlit so sánh 2 câu hỏi tiếng Việt."""
    st.set_page_config(
        page_title="So sánh câu hỏi trùng lặp tiếng Việt",
        page_icon="🔍",
        layout="wide",
    )
    st.title("So sánh 2 Câu hỏi Tiếng Việt (PhoBERT Cross-Encoder)")
    st.caption("Kiểm tra trực tiếp hai câu hỏi có trùng ý nghĩa hay không.")

    client, default_threshold = _render_sidebar(DEFAULT_API_URL)
    _render_check_pair_ui(client, default_threshold)


if __name__ == "__main__":
    main()

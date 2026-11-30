from __future__ import annotations

import json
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
DEFAULT_THRESHOLD = 0.58


def fetch_backend_health(client: DetectorApiClient) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch backend health safely, returning (health_dict, error_message)."""
    try:
        return client.health(), None
    except ApiClientError as exc:
        return None, str(exc)


def parse_metadata_input(raw_text: str) -> dict[str, Any]:
    """Parse optional metadata string as JSON dict or plain source tag."""
    stripped = raw_text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Metadata JSON không hợp lệ: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Metadata JSON phải là một JSON object (dict).")
        return parsed
    return {"source": stripped}


def _render_sidebar(default_url: str) -> tuple[DetectorApiClient, float]:
    st.sidebar.header("Kết nối Backend API")
    api_url = st.sidebar.text_input("FastAPI Base URL", value=default_url).strip() or default_url
    client = DetectorApiClient(base_url=api_url)

    health_data, error_msg = fetch_backend_health(client)
    default_threshold = DEFAULT_THRESHOLD

    if health_data is not None:
        st.sidebar.success("API Backend: Đang hoạt động")
        st.sidebar.metric("Số câu hỏi trong FAISS", int(health_data.get("index_size", 0)))
        default_threshold = float(health_data.get("threshold", DEFAULT_THRESHOLD))
        st.sidebar.caption(f"Chế độ: `{health_data.get('mode', 'sbert')}`")
        st.sidebar.caption(f"Model: `{health_data.get('model_name', 'unknown')}`")
        if health_data.get("cross_encoder_ready"):
            st.sidebar.caption(
                f"Cross-Encoder: `{health_data.get('cross_encoder_model', 'ready')}`"
            )
        st.sidebar.caption(f"Ngưỡng mặc định (τ*): `{default_threshold:.4f}`")
    else:
        st.sidebar.error("API Backend chưa sẵn sàng")
        st.sidebar.warning(
            f"{error_msg}\n\n"
            "Khởi chạy backend bằng lệnh:\n"
            "`uvicorn api.main:app --host 127.0.0.1 --port 8000`"
        )

    return client, default_threshold


def _render_check_pair_tab(client: DetectorApiClient, default_threshold: float) -> None:
    st.subheader("So sánh độ tương đồng giữa 2 câu hỏi")
    col1, col2 = st.columns(2)
    with col1:
        q1 = st.text_area(
            "Câu hỏi 1",
            placeholder="Ví dụ: Làm thế nào để phòng tránh bệnh sốt xuất huyết?",
            height=110,
            key="pair_q1",
        )
    with col2:
        q2 = st.text_area(
            "Câu hỏi 2",
            placeholder="Ví dụ: Cách phòng ngừa sốt xuất huyết hiệu quả là gì?",
            height=110,
            key="pair_q2",
        )

    threshold = st.slider(
        "Ngưỡng quyết định trùng lặp (τ)",
        min_value=0.0,
        max_value=1.0,
        value=float(min(max(default_threshold, 0.0), 1.0)),
        step=0.01,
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
        m1.metric("Điểm so sánh cặp", f"{score:.4f}")
        m2.metric("Kết luận", "Trùng ý" if is_dup else "Khác ý")
        m3.metric("Độ trễ (Latency)", f"{latency_ms:.2f} ms")
        st.progress(min(max(score, 0.0), 1.0))

        if is_dup:
            st.success(f"Kết luận: Trùng ý (score {score:.4f} >= ngưỡng {threshold:.2f}).")
        else:
            st.info(f"Kết luận: Khác ý (score {score:.4f} < ngưỡng {threshold:.2f}).")


def _render_search_tab(client: DetectorApiClient, default_threshold: float) -> None:
    st.subheader("Tìm kiếm câu hỏi trùng lặp trong kho ViQP (FAISS)")
    query = st.text_input(
        "Nhập câu hỏi cần kiểm tra",
        placeholder="Ví dụ: Triệu chứng ban đầu của bệnh tiểu đường là gì?",
        key="search_query",
    )
    c1, c2 = st.columns(2)
    with c1:
        top_k = st.slider(
            "Số ứng viên Top-K", min_value=1, max_value=20, value=5, key="search_topk"
        )
    with c2:
        threshold = st.slider(
            "Ngưỡng lọc trùng lặp (τ)",
            min_value=0.0,
            max_value=1.0,
            value=float(min(max(default_threshold, 0.0), 1.0)),
            step=0.01,
            key="search_threshold",
        )

    if st.button("Tìm câu hỏi tương đồng", type="primary", key="btn_search"):
        if not query.strip():
            st.warning("Vui lòng nhập câu hỏi truy vấn.")
            return
        try:
            res = client.search_duplicates(query, top_k=top_k, threshold=threshold)
        except ApiClientError as exc:
            st.error(str(exc))
            return

        candidates = res.get("candidates", [])
        latency_ms = float(res.get("latency_ms", 0.0))
        st.caption(
            f"Tìm thấy **{len(candidates)}** ứng viên trong **{latency_ms:.2f} ms** "
            f"(ngưỡng τ = {float(res.get('threshold', threshold)):.4f})."
        )
        if not candidates:
            st.info("Kho chỉ mục hiện đang trống hoặc chưa có ứng viên phù hợp.")
            return

        rows = [
            {
                "Hạng": idx + 1,
                "ID": cand["id"],
                "Câu hỏi trong kho": cand["raw_text"],
                "Cosine Score": round(float(cand["score"]), 4),
                "Trùng lặp": "Có" if cand["is_duplicate"] else "Không",
            }
            for idx, cand in enumerate(candidates)
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_add_tab(client: DetectorApiClient) -> None:
    st.subheader("Thêm câu hỏi mới vào chỉ mục FAISS")
    question = st.text_area(
        "Nội dung câu hỏi mới",
        placeholder="Ví dụ: Thủ tục cấp lại căn cước công dân bị mất cần giấy tờ gì?",
        height=100,
        key="add_question",
    )
    meta_raw = st.text_input(
        "Metadata tùy chọn (chuỗi nguồn hoặc JSON object)",
        placeholder='Ví dụ: manual_demo hoặc {"topic": "hanh_chinh"}',
        key="add_metadata",
    )

    if st.button("Thêm vào FAISS Index", type="primary", key="btn_add"):
        if not question.strip():
            st.warning("Vui lòng nhập nội dung câu hỏi.")
            return
        try:
            metadata = parse_metadata_input(meta_raw)
            res = client.add_question(question, metadata=metadata)
        except (ValueError, ApiClientError) as exc:
            st.error(str(exc))
            return

        st.success(
            f"Đã thêm thành công câu hỏi ID `{res['id']}` "
            f"(tổng chỉ mục: `{res['index_size']}`, độ trễ `{float(res['latency_ms']):.2f} ms`)."
        )
        st.json(res)


def main() -> None:
    """Render the Streamlit Duplicate Question Detection demo application."""
    st.set_page_config(
        page_title="Vietnamese Duplicate Question Detection",
        page_icon="🔍",
        layout="wide",
    )
    st.title("Phát hiện Câu hỏi Trùng lặp Tiếng Việt (SBERT + FAISS)")
    st.caption(
        "Demo kết nối tới FastAPI backend sử dụng `vietnamese-bi-encoder` "
        "tinh chỉnh trên `SCM-LAB/ViQP`."
    )

    client, default_threshold = _render_sidebar(DEFAULT_API_URL)
    tab_pair, tab_search, tab_add = st.tabs(
        [
            "So sánh 2 câu hỏi",
            "Tìm câu hỏi trùng lặp",
            "Thêm câu hỏi mới",
        ]
    )

    with tab_pair:
        _render_check_pair_tab(client, default_threshold)
    with tab_search:
        _render_search_tab(client, default_threshold)
    with tab_add:
        _render_add_tab(client)


if __name__ == "__main__":
    main()

import os
import re
import io
import urllib.parse
import xml.etree.ElementTree as ET
import requests
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

# ==========================================
# 0. 페이지 기본 설정 및 한글 폰트 자동 설정
# ==========================================
st.set_page_config(
    page_title="Career Insight | AI 시대 청년 취업 분석",
    layout="wide"
)


def set_korean_font():
    """운영체제(Linux, macOS, Windows)별 한글 폰트 자동 적용"""
    font_paths = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # Streamlit Cloud (Linux)
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",   # macOS 기본 폰트
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",           # macOS 최신 폰트
        "C:/Windows/Fonts/malgun.ttf",                          # Windows 맑은 고딕
    ]
    for path in font_paths:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            font_name = fm.FontProperties(fname=path).get_name()
            plt.rc("font", family=font_name)
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rc("font", family="AppleGothic")
    plt.rcParams["axes.unicode_minus"] = False


set_korean_font()


# ==========================================
# 1. CSV 인코딩 예외 처리 및 원본 미리보기 함수
# ==========================================
def read_raw_bytes(source):
    """파일 경로(str) 또는 Streamlit 업로드 객체에서 바이트 읽기"""
    if isinstance(source, str):
        with open(source, "rb") as f:
            return f.read()
    source.seek(0)
    data = source.read()
    source.seek(0)
    return data


def decode_csv_text(raw_bytes):
    """UTF-8 우선 시도 후 실패 시 CP949/EUC-KR로 디코딩 (한글 깨짐 방지)"""
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("cp949", errors="replace"), "cp949(fallback)"


def to_number(val):
    """쉼표, 퍼센트, 하이픈 등이 섞인 문자열을 숫자로 변환"""
    text = str(val).replace(",", "").replace("%", "").strip()
    if text in ("", "-", "nan", "None", "null"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


# ==========================================
# 2. KESS / KOSIS 실제 다운로드 CSV 전용 전처리(정제) 함수
# ==========================================
def parse_kess_csv(source):
    """
    KOSIS에서 내려받은 KESS 계열별 취업통계 CSV를 분석용 세로형 데이터프레임으로 정제
    - 2줄 머리글(연도 + 항목명) 자동 인식
    - 중복 연산 방지를 위해 '소계' 행 자동 제외
    - 파생 변수 '취업대상자수(추정)' 및 '대계열' 생성
    """
    raw_bytes = read_raw_bytes(source)
    text, used_enc = decode_csv_text(raw_bytes)
    preview_lines = "\n".join(text.splitlines()[:20])

    df_check = pd.read_csv(io.StringIO(text))
    if "연도" in df_check.columns and "전공계열" in df_check.columns:
        df_out = df_check.copy()
    else:
        raw_df = pd.read_csv(io.StringIO(text), header=None)
        row_years = raw_df.iloc[0].tolist()
        row_metrics = raw_df.iloc[1].tolist()

        records = {}
        for r_idx in range(2, len(raw_df)):
            major_raw = str(raw_df.iloc[r_idx, 1]).strip() if raw_df.shape[1] > 1 else ""
            if major_raw in ("", "nan"):
                major_raw = str(raw_df.iloc[r_idx, 0]).strip()

            if any(skip in major_raw for skip in ["소계", "합계", "총계", "학제"]) or major_raw == "계":
                continue

            if not any(m in major_raw for m in ["인문", "사회", "자연", "공학"]):
                continue

            for c_idx in range(2, raw_df.shape[1]):
                y_match = re.search(r"(20\d{2})", str(row_years[c_idx]))
                if not y_match:
                    continue
                year = int(y_match.group(1))
                metric_name = str(row_metrics[c_idx]).strip()
                val = to_number(raw_df.iloc[r_idx, c_idx])

                key = (year, major_raw)
                if key not in records:
                    records[key] = {"연도": year, "전공계열": major_raw}

                if "졸업자" in metric_name:
                    records[key]["졸업자수"] = val
                elif "취업률" in metric_name:
                    records[key]["취업률"] = val
                elif "취업자" in metric_name:
                    records[key]["취업자수"] = val
                elif "취업대상자" in metric_name:
                    records[key]["취업대상자수"] = val

        df_out = pd.DataFrame(list(records.values()))

    if df_out.empty or "연도" not in df_out.columns:
        return pd.DataFrame(), preview_lines, used_enc

    df_out["연도"] = pd.to_numeric(df_out["연도"], errors="coerce").astype("Int64")
    df_out = df_out.dropna(subset=["연도"]).copy()
    df_out["연도"] = df_out["연도"].astype(int)

    for col in ["졸업자수", "취업대상자수", "취업자수", "취업률"]:
        if col in df_out.columns:
            df_out[col] = df_out[col].apply(to_number)

    if "취업대상자수" not in df_out.columns and {"취업자수", "취업률"}.issubset(df_out.columns):
        df_out["취업대상자수(추정)"] = (df_out["취업자수"] / (df_out["취업률"] / 100.0)).round(0)

    df_out["대계열"] = df_out["전공계열"].apply(standardize_major_group)
    df_out = df_out.sort_values(["연도", "전공계열"]).reset_index(drop=True)
    return df_out, preview_lines, used_enc


def parse_kosis_csv(source):
    """
    KOSIS 연령별 경제활동인구(15~29세) CSV를 분석용 세로형 데이터프레임으로 정제
    - 2줄 머리글(연도 + 항목명) 자동 인식
    """
    raw_bytes = read_raw_bytes(source)
    text, used_enc = decode_csv_text(raw_bytes)
    preview_lines = "\n".join(text.splitlines()[:20])

    df_check = pd.read_csv(io.StringIO(text))
    if "연도" in df_check.columns and "고용률" in df_check.columns:
        df_out = df_check.copy()
    else:
        raw_df = pd.read_csv(io.StringIO(text), header=None)
        row_years = raw_df.iloc[0].tolist()
        row_metrics = raw_df.iloc[1].tolist()

        target_row_idx = 2
        for r_idx in range(2, len(raw_df)):
            row_label = " ".join(raw_df.iloc[r_idx, :2].astype(str).tolist())
            if "15" in row_label and "29" in row_label:
                target_row_idx = r_idx
                break

        records = {}
        for c_idx in range(1, raw_df.shape[1]):
            y_match = re.search(r"(20\d{2})", str(row_years[c_idx]))
            if not y_match:
                continue
            year = int(y_match.group(1))
            metric_name = str(row_metrics[c_idx]).strip()
            val = to_number(raw_df.iloc[target_row_idx, c_idx])

            if year not in records:
                records[year] = {"연도": year}

            if "경제활동인구" in metric_name:
                records[year]["경제활동인구"] = val
            elif "인구" in metric_name:
                records[year]["청년인구"] = val
            elif "취업자" in metric_name:
                records[year]["청년취업자수"] = val
            elif "실업자" in metric_name:
                records[year]["청년실업자수"] = val
            elif "고용률" in metric_name:
                records[year]["고용률"] = val
            elif "실업률" in metric_name:
                records[year]["실업률"] = val

        df_out = pd.DataFrame(list(records.values()))

    if df_out.empty or "연도" not in df_out.columns:
        return pd.DataFrame(), preview_lines, used_enc

    df_out["연도"] = pd.to_numeric(df_out["연도"], errors="coerce").astype("Int64")
    df_out = df_out.dropna(subset=["연도"]).copy()
    df_out["연도"] = df_out["연도"].astype(int)
    for col in ["청년인구", "경제활동인구", "청년취업자수", "청년실업자수", "고용률", "실업률"]:
        if col in df_out.columns:
            df_out[col] = df_out[col].apply(to_number)

    df_out = df_out.sort_values("연도").reset_index(drop=True)
    return df_out, preview_lines, used_enc


# ==========================================
# 3. 공공데이터포털 Open API 실시간 수집 및 XML 파싱
# ==========================================
API_URL = "https://apis.data.go.kr/B551982/openApiEmployInfo/openXmlEmployInfo"
SIDO_CODES = [f"0070{i:02d}" for i in range(1, 18)]


def fetch_public_jobs(api_key, target_sido="전체(전국 17개 시도)"):
    """공공데이터포털 채용정보 Open API 호출 (인증키는 코드에 저장하지 않음)"""
    clean_key = urllib.parse.unquote(api_key.strip())
    codes_to_fetch = SIDO_CODES if target_sido == "전체(전국 17개 시도)" else [target_sido.strip()]

    all_rows = []
    raw_preview = ""
    last_error = None

    progress_bar = st.sidebar.progress(0)
    for idx, sido_cd in enumerate(codes_to_fetch):
        params = {
            "serviceKey": clean_key,
            "sidoCd": sido_cd,
            "type": "xml",
        }
        try:
            res = requests.get(API_URL, params=params, timeout=15)
            res.raise_for_status()
        except Exception as e:
            last_error = f"네트워크 오류({sido_cd}): {e}"
            progress_bar.progress((idx + 1) / len(codes_to_fetch))
            continue

        text = res.text.strip()
        if not raw_preview:
            raw_preview = text

        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            last_error = f"XML 파싱 오류({sido_cd})"
            progress_bar.progress((idx + 1) / len(codes_to_fetch))
            continue

        auth_err = root.find(".//returnAuthMsg")
        if auth_err is not None and auth_err.text:
            last_error = f"API 인증 오류: {auth_err.text}"
            raw_preview = text
            break

        res_code = root.find(".//resultCode")
        res_msg = root.find(".//resultMsg")
        if res_code is not None and res_code.text and res_code.text.strip() not in ("0", "00", "000", "NORMAL_CODE"):
            msg_val = res_msg.text.strip() if (res_msg is not None and res_msg.text) else ""
            last_error = f"API 응답 코드 {res_code.text.strip()} ({msg_val})"
            progress_bar.progress((idx + 1) / len(codes_to_fetch))
            continue

        items = root.findall(".//item")
        if items:
            raw_preview = text
            for item in items:
                row_dict = {child.tag: (child.text or "").strip() for child in item}
                all_rows.append(row_dict)

        progress_bar.progress((idx + 1) / len(codes_to_fetch))

    progress_bar.empty()

    if all_rows:
        return pd.DataFrame(all_rows), raw_preview, None
    return pd.DataFrame(), raw_preview, last_error or "수집된 데이터가 없습니다."


def split_api_to_list_and_detail(df_raw):
    """
    실제 공공데이터포털 Open API XML 태그(<NO>, <ENT_TITLE>, <DUTY_DETAIL> 등)에 맞춰
    기본 공고 목록 테이블과 상세 직무 정보 테이블로 분리 (ID 기준 병합용)
    """
    df = df_raw.reset_index(drop=True).copy()

    def get_col(candidates, default="-"):
        if isinstance(candidates, str):
            candidates = [candidates]
        for name in candidates:
            if name in df.columns:
                s = df[name].fillna(default).astype(str).str.strip()
                return s.where(~s.isin(["null", "nan", "None", ""]), default)
        return pd.Series([default] * len(df), index=df.index)

    # 고유 공고 번호 <NO>를 정확히 채용공고ID로 지정
    if "NO" in df.columns:
        ids = get_col("NO", "")
    elif "채용공고ID" in df.columns:
        ids = get_col("채용공고ID", "")
    else:
        ids = pd.Series([f"API_{i+1}" for i in range(len(df))], index=df.index)

    # 직무내용(DUTY_DETAIL) + 자격증(ENT_LICENSE1~4) + 우대(SPECIAL_ITEM) + 첨부파일명 통합
    detail_cols = [
        "DUTY_DETAIL", "ENT_LICENSE1", "ENT_LICENSE2", "ENT_LICENSE3", "ENT_LICENSE4",
        "SPECIAL_ITEM", "FILE_NAME1", "JOB_SEEK_ETC"
    ]
    existing_detail_cols = [c for c in detail_cols if c in df.columns]
    if existing_detail_cols:
        detail_df = df[existing_detail_cols].fillna("").astype(str)
        detail_df = detail_df.apply(
            lambda col: col.where(~col.str.strip().isin(["null", "nan", "None", "-"]), "")
        )
        detail_text = detail_df.agg(" ".join, axis=1)
        detail_text = detail_text.str.replace(r"\s+", " ", regex=True).str.strip()
    elif "직무내용" in df.columns:
        detail_text = get_col("직무내용", "")
    else:
        detail_text = pd.Series([""] * len(df), index=df.index)

    df_list = pd.DataFrame({
        "채용공고ID": ids,
        "공고제목": get_col(["ENT_TITLE", "공고제목"], "제목없음"),
        "기업명": get_col(["ENT_NAME", "기업명"], "공공기관"),
        "모집직종": get_col(["ENT_RECRUIT", "모집직종"], "기타"),
        "근무지역": get_col(["SIDO_CD", "근무지역"], "전국"),
        "고용형태": get_col(["JOB_TYPE", "고용형태"], "정규/기간제"),
        "경력조건": get_col(["EMPLOY_GB", "경력조건"], "경력무관"),
        "채용인원": pd.to_numeric(get_col(["EMPLOY_NUM", "채용인원"], "0"), errors="coerce").fillna(0).astype(int),
        "등록일": get_col(["PUB_DATE", "등록일"], "-"),
    })

    df_detail = pd.DataFrame({
        "채용공고ID": ids,
        "직무내용": detail_text,
        "연봉정보": get_col(["YEARINCOME", "연봉정보"], "-"),
        "전형방법": get_col(["JUDGE_METHOD", "전형방법"], "-"),
    })
    return df_list, df_detail


# ==========================================
# 4. 데이터 표준화 및 텍스트 분석 함수
# ==========================================
AI_KEYWORDS_CORE = ["AI", "인공지능", "생성형 AI", "ChatGPT", "머신러닝", "딥러닝"]
AI_KEYWORDS_DIGITAL = [
    "AI", "인공지능", "생성형 AI", "ChatGPT", "머신러닝", "딥러닝",
    "빅데이터", "데이터", "디지털", "전산", "SW", "소프트웨어", "정보화"
]


def standardize_major_group(val):
    """전공 계열을 인문·사회계열과 자연·공학계열로 대분류"""
    text = str(val).strip()
    if any(k in text for k in ["인문", "사회"]):
        return "인문·사회계열"
    elif any(k in text for k in ["자연", "공학"]):
        return "자연·공학계열"
    return "기타"


def standardize_career(val):
    """경력 조건 표기를 신입, 경력, 경력무관, 기타로 표준화"""
    text = str(val).strip()
    if any(k in text for k in ["무관", "관계없음", "신입+경력", "신입/경력"]) or ("신입" in text and "경력" in text):
        return "경력무관(신입+경력)"
    elif "신입" in text:
        return "신입"
    elif "경력" in text:
        return "경력"
    return "기타"


def standardize_job_group(row):
    """모집직종, 공고제목, 직무내용을 종합하여 직군 표준화"""
    combined = f"{row.get('모집직종', '')} {row.get('공고제목', '')} {row.get('직무내용', '')}"
    if any(k in combined for k in ["IT", "개발", "SW", "소프트웨어", "전산", "정보통신", "데이터", "AI", "인공지능", "프로그래밍", "시스템"]):
        return "IT·개발·전산"
    elif any(k in combined for k in ["사무", "행정", "경영", "마케팅", "홍보", "디자인", "기획", "회계", "일반직", "운영직"]):
        return "사무·마케팅·디자인·행정"
    elif any(k in combined for k in ["기술", "시설", "전기", "기계", "토목", "건축", "환경", "안전", "운전", "정비"]):
        return "기술·시설·현장"
    return "기타 직군"


def clean_and_merge_jobs(df_list, df_detail, keywords, join_how="inner"):
    """채용공고 ID 기준 중복 제거, 목록-상세 병합, 표준화 및 AI 키워드 추출"""
    w_list = df_list.copy()
    w_detail = df_detail.copy()

    before_dup = len(w_list)
    w_list = w_list.drop_duplicates(subset=["채용공고ID"])
    after_dup = len(w_list)
    w_detail = w_detail.drop_duplicates(subset=["채용공고ID"])

    merged = pd.merge(w_list, w_detail, on="채용공고ID", how=join_how)
    merged["경력분류"] = merged["경력조건"].apply(standardize_career)
    merged["직군구분"] = merged.apply(standardize_job_group, axis=1)

    title_s = merged["공고제목"].fillna("").astype(str)
    desc_s = merged["직무내용"].fillna("").astype(str)
    merged["분석텍스트"] = title_s + " " + desc_s

    pattern = "|".join([re.escape(k) for k in keywords])
    merged["AI역량요구"] = merged["분석텍스트"].apply(
        lambda x: "요구함" if bool(re.search(pattern, x, flags=re.IGNORECASE)) else "미요구"
    )

    stats = {
        "before_dup": before_dup,
        "after_dup": after_dup,
        "removed_dup": before_dup - after_dup
    }
    return merged, stats


@st.cache_data
def load_fallback_sample_data():
    """로컬 파일 및 API 수집 전 화면 확인을 위한 기본 예시 데이터"""
    kess = pd.DataFrame([
        (2020, "인문계열", 37749, 16620, 52.8),
        (2020, "사회계열", 89255, 47044, 58.8),
        (2020, "공학계열", 83350, 47382, 64.3),
        (2020, "자연계열", 37439, 17566, 58.2),
        (2021, "인문계열", 36841, 17443, 57.3),
        (2021, "사회계열", 89202, 49321, 62.0),
        (2021, "공학계열", 85571, 49818, 66.4),
        (2021, "자연계열", 37203, 18151, 61.0),
        (2022, "인문계열", 38341, 18729, 59.3),
        (2022, "사회계열", 92070, 52044, 64.1),
        (2022, "공학계열", 88996, 54560, 69.6),
        (2022, "자연계열", 38378, 19297, 63.0),
        (2023, "인문계열", 34181, 15740, 57.6),
        (2023, "사회계열", 84633, 46020, 62.7),
        (2023, "공학계열", 85569, 49210, 66.7),
        (2023, "자연계열", 35550, 16950, 61.2),
    ], columns=["연도", "전공계열", "졸업자수", "취업자수", "취업률"])
    kess["대계열"] = kess["전공계열"].apply(standardize_major_group)

    kosis = pd.DataFrame([
        (2020, 8911, 4133, 3763, 370, 42.2, 9.0),
        (2021, 8770, 4203, 3877, 326, 44.2, 7.8),
        (2022, 8595, 4280, 4005, 275, 46.6, 6.4),
        (2023, 8416, 4158, 3913, 245, 46.5, 5.9),
        (2024, 8210, 4025, 3785, 240, 46.1, 6.0),
    ], columns=["연도", "청년인구", "경제활동인구", "청년취업자수", "청년실업자수", "고용률", "실업률"])

    sample_jobs = pd.DataFrame([
        {"NO": "1001", "ENT_TITLE": "AI 기반 데이터 분석 및 백엔드 개발자 채용", "ENT_NAME": "샘플공사A", "ENT_RECRUIT": "전산직", "SIDO_CD": "서울특별시", "JOB_TYPE": "정규직", "EMPLOY_GB": "경력", "EMPLOY_NUM": "3", "PUB_DATE": "2026-11-01", "DUTY_DETAIL": "Python 머신러닝 딥러닝 인공지능 모델 운영"},
        {"NO": "1002", "ENT_TITLE": "일반 행정 및 홍보 마케팅 담당자 모집", "ENT_NAME": "샘플공사B", "ENT_RECRUIT": "행정직", "SIDO_CD": "경기도", "JOB_TYPE": "정규직", "EMPLOY_GB": "신입", "EMPLOY_NUM": "5", "PUB_DATE": "2026-11-05", "DUTY_DETAIL": "ChatGPT 생성형 AI 활용 콘텐츠 기획 및 사무"},
        {"NO": "1003", "ENT_TITLE": "시설 안전 및 전기 운영 담당자", "ENT_NAME": "샘플공사C", "ENT_RECRUIT": "기술직", "SIDO_CD": "부산광역시", "JOB_TYPE": "기간제", "EMPLOY_GB": "신입+경력", "EMPLOY_NUM": "2", "PUB_DATE": "2026-11-10", "DUTY_DETAIL": "시설물 점검 및 안전 관리"},
    ])
    return kess, kosis, sample_jobs


# ==========================================
# 5. 세션 상태 초기화
# ==========================================
for key, val in [("api_jobs_raw", None), ("api_raw_xml", ""), ("api_error", None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ==========================================
# 6. 사이드바: Open API 수집 및 파일 업로드
# ==========================================
st.sidebar.title("Career Insight")
st.sidebar.caption("AI 시대 청년 취업 현황 및 채용 기회 분석")

st.sidebar.subheader("1. Open API 실시간 채용공고 수집")
st.sidebar.caption("보안을 위해 인증키는 코드에 저장하지 않고 실행 시 입력합니다.")

default_env_key = os.environ.get("DATA_GO_KR_KEY", "")
api_key_input = st.sidebar.text_input(
    "공공데이터포털 인증키 (Decoding)",
    value=default_env_key,
    type="password",
    placeholder="인증키를 붙여넣으세요"
)
selected_sido = st.sidebar.selectbox(
    "조회할 시도코드 (sidoCd)",
    options=["전체(전국 17개 시도)"] + SIDO_CODES,
    index=0
)

if st.sidebar.button("Open API 채용공고 수집", type="primary", use_container_width=True):
    if not api_key_input.strip():
        st.sidebar.warning("먼저 공공데이터포털 인증키를 입력해 주세요.")
    else:
        with st.spinner("전국 지방공기업 채용공고를 수집 중입니다..."):
            df_api, raw_xml, err = fetch_public_jobs(api_key_input, target_sido=selected_sido)
            st.session_state["api_raw_xml"] = raw_xml
            st.session_state["api_error"] = err
            if not df_api.empty:
                st.session_state["api_jobs_raw"] = df_api
                st.sidebar.success(f"총 {len(df_api)}건 수집 완료")
            else:
                st.sidebar.error(err or "수집된 데이터가 없습니다.")

if st.session_state["api_jobs_raw"] is not None:
    csv_bytes = st.session_state["api_jobs_raw"].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.sidebar.download_button(
        label="수집한 API 데이터 CSV 저장 (jobs_api_raw.csv)",
        data=csv_bytes,
        file_name="jobs_api_raw.csv",
        mime="text/csv",
        use_container_width=True
    )

st.sidebar.divider()
st.sidebar.subheader("2. 통계 CSV 파일 업로드 (선택)")
st.sidebar.caption("폴더 내 kess_employment.csv / kosis_youth.csv가 있으면 자동 로드됩니다.")
up_kess = st.sidebar.file_uploader("KESS 전공 계열별 취업률 CSV", type=["csv"])
up_kosis = st.sidebar.file_uploader("KOSIS 청년 고용통계 CSV", type=["csv"])
up_jobs = st.sidebar.file_uploader("저장해 둔 Open API 채용 CSV (선택)", type=["csv"])

st.sidebar.divider()
st.sidebar.subheader("3. AI 키워드 분석 범위")
kw_mode = st.sidebar.radio(
    "키워드 세트 선택",
    ["기획서 핵심 AI 키워드 (6개)", "AI + 디지털·전산 확장 키워드 (13개)"],
    index=0
)
active_keywords = AI_KEYWORDS_CORE if kw_mode.startswith("기획서") else AI_KEYWORDS_DIGITAL


# ==========================================
# 7. 실제 데이터 자동 로드 (업로드 > 로컬 폴더 > 샘플)
# ==========================================
sample_kess, sample_kosis, sample_jobs_raw = load_fallback_sample_data()
kess_preview, kosis_preview = "", ""
kess_source_label, kosis_source_label, jobs_source_label = "샘플 데이터", "샘플 데이터", "샘플 데이터"

# (1) KESS 로드
if up_kess is not None:
    parsed_kess, kess_preview, enc = parse_kess_csv(up_kess)
    if not parsed_kess.empty:
        df_kess = parsed_kess
        kess_source_label = f"업로드 CSV ({enc})"
    else:
        df_kess = sample_kess
elif os.path.exists("kess_employment.csv"):
    parsed_kess, kess_preview, enc = parse_kess_csv("kess_employment.csv")
    if not parsed_kess.empty:
        df_kess = parsed_kess
        kess_source_label = f"로컬 kess_employment.csv ({enc})"
    else:
        df_kess = sample_kess
else:
    df_kess = sample_kess

# (2) KOSIS 로드
if up_kosis is not None:
    parsed_kosis, kosis_preview, enc = parse_kosis_csv(up_kosis)
    if not parsed_kosis.empty:
        df_kosis = parsed_kosis
        kosis_source_label = f"업로드 CSV ({enc})"
    else:
        df_kosis = sample_kosis
elif os.path.exists("kosis_youth.csv"):
    parsed_kosis, kosis_preview, enc = parse_kosis_csv("kosis_youth.csv")
    if not parsed_kosis.empty:
        df_kosis = parsed_kosis
        kosis_source_label = f"로컬 kosis_youth.csv ({enc})"
    else:
        df_kosis = sample_kosis
else:
    df_kosis = sample_kosis

# (3) 채용공고 로드 (실시간 API > 업로드 CSV > 로컬 CSV > 샘플)
if st.session_state["api_jobs_raw"] is not None:
    raw_jobs_df = st.session_state["api_jobs_raw"]
    jobs_source_label = f"실시간 Open API ({len(raw_jobs_df)}건)"
elif up_jobs is not None:
    raw_bytes = read_raw_bytes(up_jobs)
    txt, enc = decode_csv_text(raw_bytes)
    raw_jobs_df = pd.read_csv(io.StringIO(txt))
    jobs_source_label = f"업로드 채용 CSV ({len(raw_jobs_df)}건)"
elif os.path.exists("jobs_api_raw.csv"):
    raw_bytes = read_raw_bytes("jobs_api_raw.csv")
    txt, enc = decode_csv_text(raw_bytes)
    raw_jobs_df = pd.read_csv(io.StringIO(txt))
    jobs_source_label = f"로컬 jobs_api_raw.csv ({len(raw_jobs_df)}건)"
else:
    raw_jobs_df = sample_jobs_raw

raw_jobs_list, raw_jobs_detail = split_api_to_list_and_detail(raw_jobs_df)
df_jobs_clean, jobs_stats = clean_and_merge_jobs(raw_jobs_list, raw_jobs_detail, active_keywords, join_how="inner")


# ==========================================
# 8. 메인 타이틀 및 데이터 연결 현황
# ==========================================
st.title("Career Insight: AI 시대 청년 취업 및 채용 기회 분석")
st.caption(f"적용 데이터 현황 | KESS: {kess_source_label} / KOSIS: {kosis_source_label} / 채용공고: {jobs_source_label}")

if st.session_state["api_error"]:
    st.warning(f"최근 Open API 호출 메시지: {st.session_state['api_error']}")

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "0. 데이터 정제·병합 검증",
    "1. 청년 고용시장 변화",
    "2. 전공 계열별 취업률",
    "3. 직군별 채용 수요",
    "4. AI 직무 역량 분석",
    "5. 종합 분석·시사점"
])


# ------------------------------------------
# TAB 0: 원본 확인, 정제 결과, Pandas merge() 병합 검증
# ------------------------------------------
with tab0:
    st.subheader("1) 원본 파일 및 API XML 구조 확인")
    if kess_preview:
        with st.expander("KESS 원본 CSV 내용 보기 (처음 20줄)"):
            st.text(kess_preview)
    if kosis_preview:
        with st.expander("KOSIS 원본 CSV 내용 보기 (처음 20줄)"):
            st.text(kosis_preview)
    if st.session_state["api_raw_xml"]:
        with st.expander("Open API 원본 XML 응답 보기 (처음 50줄)"):
            first_50 = "\n".join(st.session_state["api_raw_xml"].splitlines()[:50])
            st.code(first_50, language="xml")

    st.subheader("2) 채용공고 데이터 정제 및 표준화 요약")
    c1, c2, c3 = st.columns(3)
    c1.metric("원본 채용공고 수", f"{jobs_stats['before_dup']}건")
    c2.metric("고유번호(NO) 기준 중복 제거", f"{jobs_stats['removed_dup']}건")
    c3.metric("정제 완료 공고 수", f"{jobs_stats['after_dup']}건")

    st.dataframe(
        df_jobs_clean[["채용공고ID", "기업명", "공고제목", "모집직종", "직군구분", "경력조건", "경력분류", "AI역량요구"]].head(12),
        use_container_width=True
    )

    st.divider()
    st.subheader("3) Pandas merge() 데이터 병합(Join) 실습 검증")
    target_merge = st.selectbox(
        "병합할 데이터 쌍 선택",
        [
            "KESS(전공 취업률) + KOSIS(청년 고용통계) — 공통 키: 연도",
            "채용공고 기본 목록 + 직무 상세 정보 — 공통 키: 채용공고ID"
        ]
    )
    join_type = st.radio("병합(Join) 방식을 선택하세요", ["inner", "left", "right", "outer"], horizontal=True)

    if st.button("병합 실행", type="primary"):
        if target_merge.startswith("KESS"):
            merged_df = pd.merge(df_kess, df_kosis, on="연도", how=join_type)
        else:
            merged_df, _ = clean_and_merge_jobs(raw_jobs_list, raw_jobs_detail, active_keywords, join_how=join_type)

        st.write(f"**병합 완료 ({join_type.upper()} JOIN)**")
        m1, m2 = st.columns(2)
        m1.metric("전체 행 개수", f"{len(merged_df)}개")
        m2.metric("전체 결측치(NaN) 개수", f"{int(merged_df.isna().sum().sum())}개")
        st.dataframe(merged_df, use_container_width=True)


# ------------------------------------------
# TAB 1: 기능 1. 청년 고용시장 변화 분석
# ------------------------------------------
with tab1:
    st.subheader("2020년 이후 청년층(만 15~29세) 고용률 및 실업률 변화")
    min_y, max_y = int(df_kosis["연도"].min()), int(df_kosis["연도"].max())
    if min_y < max_y:
        year_range = st.slider("분석 기간 선택", min_y, max_y, (min_y, max_y), key="kosis_slider")
        kosis_filtered = df_kosis[(df_kosis["연도"] >= year_range[0]) & (df_kosis["연도"] <= year_range[1])]
    else:
        kosis_filtered = df_kosis.copy()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        if "고용률" in kosis_filtered.columns:
            ax.plot(kosis_filtered["연도"], kosis_filtered["고용률"], marker="o", linewidth=2.5, label="청년 고용률(%)", color="#2563EB")
            for _, row in kosis_filtered.iterrows():
                if pd.notna(row["고용률"]):
                    ax.text(row["연도"], row["고용률"] + 1.2, f"{row['고용률']:.1f}%", ha="center", fontsize=9)
        if "실업률" in kosis_filtered.columns:
            ax.plot(kosis_filtered["연도"], kosis_filtered["실업률"], marker="s", linewidth=2.5, label="청년 실업률(%)", color="#EF4444")
            for _, row in kosis_filtered.iterrows():
                if pd.notna(row["실업률"]):
                    ax.text(row["연도"], row["실업률"] + 1.2, f"{row['실업률']:.1f}%", ha="center", fontsize=9)
        ax.set_title("연도별 청년 고용률 vs 실업률 추이")
        ax.set_xlabel("연도")
        ax.set_ylabel("비율 (%)")
        ax.set_xticks(kosis_filtered["연도"])
        ax.set_ylim(0, 60)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        if "청년취업자수" in kosis_filtered.columns:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=kosis_filtered, x="연도", y="청년취업자수", color="#10B981", ax=ax)
            for p in ax.patches:
                ax.annotate(f"{p.get_height():,.0f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                            ha="center", va="bottom", fontsize=9)
            ax.set_title("연도별 청년 취업자 수 비교 (단위: 천 명)")
            ax.set_xlabel("연도")
            ax.set_ylabel("취업자 수 (천 명)")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("**정제된 KOSIS 청년 고용통계 표**")
    st.dataframe(kosis_filtered, use_container_width=True)


# ------------------------------------------
# TAB 2: 기능 2. 전공 계열별 취업률 비교
# ------------------------------------------
with tab2:
    st.subheader("전공 계열별 대학 졸업자 취업률 추이 및 격차 분석")
    all_majors = df_kess["전공계열"].unique().tolist()
    selected_majors = st.multiselect("비교할 전공 계열 선택", all_majors, default=all_majors)
    kess_filtered = df_kess[df_kess["전공계열"].isin(selected_majors)]

    if kess_filtered.empty:
        st.warning("최소 1개 이상의 전공 계열을 선택해 주세요.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.lineplot(data=kess_filtered, x="연도", y="취업률", hue="전공계열", marker="o", linewidth=2.5, ax=ax)
            ax.set_title("연도별 4대 전공 계열 취업률 변화")
            ax.set_xlabel("졸업 연도")
            ax.set_ylabel("취업률 (%)")
            ax.set_xticks(sorted(kess_filtered["연도"].unique()))
            ax.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            grp_df = df_kess.groupby(["연도", "대계열"])["취업률"].mean().unstack()
            if {"인문·사회계열", "자연·공학계열"}.issubset(grp_df.columns):
                grp_df["격차(%p)"] = grp_df["자연·공학계열"] - grp_df["인문·사회계열"]
                fig, ax = plt.subplots(figsize=(6, 4))
                grp_df[["인문·사회계열", "자연·공학계열"]].plot(kind="bar", ax=ax, color=["#F59E0B", "#3B82F6"])
                ax.set_title("인문·사회계열 vs 자연·공학계열 평균 취업률")
                ax.set_xlabel("졸업 연도")
                ax.set_ylabel("평균 취업률 (%)")
                ax.tick_params(axis="x", rotation=0)
                ax.set_ylim(0, 85)
                ax.grid(axis="y", linestyle="--", alpha=0.4)
                st.pyplot(fig)
                plt.close(fig)

        st.markdown("**연도별 대계열 평균 취업률 및 격차(%p)**")
        st.dataframe(grp_df.round(2), use_container_width=True)

        st.markdown("**정제된 KESS 전공 계열별 상세 데이터 (소계 제외)**")
        st.dataframe(kess_filtered, use_container_width=True)


# ------------------------------------------
# TAB 3: 기능 3. 직군별 채용 수요 분석
# ------------------------------------------
with tab3:
    st.subheader("직군별 채용공고 수 및 경력 조건 비교")
    all_groups = df_jobs_clean["직군구분"].unique().tolist()
    selected_groups = st.multiselect("분석할 직군 그룹 선택", all_groups, default=all_groups)
    jobs_filtered = df_jobs_clean[df_jobs_clean["직군구분"].isin(selected_groups)]

    if jobs_filtered.empty:
        st.warning("최소 1개 이상의 직군을 선택해 주세요.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            grp_counts = jobs_filtered["직군구분"].value_counts().reset_index()
            grp_counts.columns = ["직군구분", "공고수"]
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=grp_counts, x="공고수", y="직군구분", hue="직군구분", palette="Set2", legend=False, ax=ax)
            for p in ax.patches:
                ax.annotate(f"{int(p.get_width())}건", (p.get_width() + 0.5, p.get_y() + p.get_height() / 2),
                            va="center", fontsize=9)
            ax.set_title("표준화 직군별 채용공고 수 비교")
            ax.set_xlabel("채용공고 수 (건)")
            ax.set_ylabel("직군 구분")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            career_ratio = pd.crosstab(jobs_filtered["직군구분"], jobs_filtered["경력분류"], normalize="index") * 100
            fig, ax = plt.subplots(figsize=(6, 4))
            career_ratio.plot(kind="bar", stacked=True, ax=ax, colormap="Pastel1")
            ax.set_title("직군별 경력 조건 비율 (누적 막대)")
            ax.set_xlabel("직군 구분")
            ax.set_ylabel("비율 (%)")
            ax.tick_params(axis="x", rotation=15)
            ax.legend(title="경력 조건", bbox_to_anchor=(1.02, 1), loc="upper left")
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**직군별 경력 조건 비율표 (%)**")
        st.dataframe(career_ratio.round(1), use_container_width=True)


# ------------------------------------------
# TAB 4: 기능 4. AI 관련 직무 역량 분석
# ------------------------------------------
with tab4:
    st.subheader(f"채용공고 내 AI 관련 키워드 분석 ({kw_mode})")
    col1, col2 = st.columns(2)

    with col1:
        kw_counts = []
        for kw in active_keywords:
            cnt = df_jobs_clean["분석텍스트"].str.contains(re.escape(kw), case=False, na=False).sum()
            kw_counts.append({"키워드": kw, "등장공고수": int(cnt)})
        df_kw = pd.DataFrame(kw_counts).sort_values("등장공고수", ascending=False)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=df_kw, x="등장공고수", y="키워드", color="#6366F1", ax=ax)
        for p in ax.patches:
            ax.annotate(f"{int(p.get_width())}건", (p.get_width() + 0.1, p.get_y() + p.get_height() / 2),
                        va="center", fontsize=9)
        ax.set_title("키워드별 등장 공고 수")
        ax.set_xlabel("등장 공고 수 (건)")
        ax.set_ylabel("키워드")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        ai_by_group = (
            df_jobs_clean.groupby("직군구분")["AI역량요구"]
            .apply(lambda s: (s == "요구함").mean() * 100)
            .reset_index(name="AI요구비율(%)")
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=ai_by_group, x="직군구분", y="AI요구비율(%)", hue="직군구분", palette="coolwarm", legend=False, ax=ax)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.set_title("직군별 AI·디지털 역량 요구 공고 비율")
        ax.set_xlabel("직군 구분")
        ax.set_ylabel("포함 비율 (%)")
        ax.tick_params(axis="x", rotation=15)
        max_ai = float(ai_by_group["AI요구비율(%)"].max()) if not ai_by_group.empty else 0.0
        ax.set_ylim(0, max(max_ai + 15, 30))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)

    ai_only = df_jobs_clean[df_jobs_clean["AI역량요구"] == "요구함"]
    if not ai_only.empty:
        st.markdown("**AI 관련 키워드 포함 공고의 직군별 경력 조건 분포**")
        st.dataframe(pd.crosstab(ai_only["직군구분"], ai_only["경력분류"]), use_container_width=True)
        st.markdown(f"**AI 관련 키워드 포함 실제 채용공고 ({len(ai_only)}건)**")
        st.dataframe(
            ai_only[["채용공고ID", "기업명", "근무지역", "직군구분", "경력분류", "공고제목", "직무내용"]].head(20),
            use_container_width=True
        )
    else:
        st.info("현재 선택된 키워드 세트와 일치하는 공고가 없습니다. 왼쪽 사이드바에서 'AI + 디지털·전산 확장 키워드'로 변경해 확인해 보세요.")


# ------------------------------------------
# TAB 5: 기능 5. 종합 분석 결과 및 시사점
# ------------------------------------------
with tab5:
    st.subheader("종합 분석 결과 및 청년 구직자 시사점")

    latest_kess_year = int(df_kess["연도"].max())
    latest_kess = df_kess[df_kess["연도"] == latest_kess_year]
    hum_soc_rate = latest_kess[latest_kess["대계열"] == "인문·사회계열"]["취업률"].mean()
    nat_eng_rate = latest_kess[latest_kess["대계열"] == "자연·공학계열"]["취업률"].mean()
    total_ai_ratio = (df_jobs_clean["AI역량요구"] == "요구함").mean() * 100

    k1, k2, k3 = st.columns(3)
    k1.metric(f"{latest_kess_year} 인문·사회 평균 취업률", f"{hum_soc_rate:.1f}%" if pd.notna(hum_soc_rate) else "-")
    delta_txt = f"+{nat_eng_rate - hum_soc_rate:.1f}%p" if (pd.notna(nat_eng_rate) and pd.notna(hum_soc_rate)) else None
    k2.metric(f"{latest_kess_year} 자연·공학 평균 취업률", f"{nat_eng_rate:.1f}%" if pd.notna(nat_eng_rate) else "-", delta=delta_txt)
    k3.metric(f"채용공고 중 관련 키워드 포함 비율 ({len(df_jobs_clean)}건 기준)", f"{total_ai_ratio:.1f}%")

    st.markdown("""
    ### 핵심 연구 질문별 분석 요약
    1. **청년 고용시장 추이(KOSIS):** 2020년 이후 회복세를 보인 만 15~29세 청년 고용률과 실업률의 연도별 변동을 확인하고, 전체 청년 노동시장의 흐름을 파악했습니다.
    2. **전공 계열별 취업률 격차(KESS):** 모든 연도에서 자연·공학계열의 평균 취업률이 인문·사회계열보다 높게 유지되며, 특히 공학계열과 인문계열 간 격차가 뚜렷하게 나타납니다.
    3. **직군별 채용 수요 및 경력 조건(Open API):** 실제 공공기관·지방공기업 채용공고에서 사무·행정, 기술·시설, IT·전산 직군별로 신입·경력·경력무관 채용 비율의 차이를 확인했습니다.
    4. **AI·디지털 역량 요구 및 데이터 한계점:** 지방공기업·공공기관 중심 Open API 데이터는 일반 민간 IT 기업 대비 AI 직무 비중이 상대적으로 낮게 나타나는 **표본 선택 편향**이 존재하므로, 보고서 해석 시 공공·민간 채용시장의 구조적 차이를 함께 고려해야 합니다.

    ### 청년 구직자 취업 준비 시사점
    * **인문·사회계열:** 전공 역량에 더해 생성형 AI 기반 문서·콘텐츠 자동화 및 데이터 리터러시를 결합한 직무 융합형 포트폴리오가 중요합니다.
    * **자연·공학계열:** 경력직·실무형 인재 선호 경향에 대비해 실제 데이터 처리, API 연동, 서비스 구현 경험 등 실전 프로젝트 역량을 강화할 필요가 있습니다.
    """)
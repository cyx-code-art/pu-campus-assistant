import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jieba
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "pu_data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
CALENDAR_PATH = DATA_DIR / "calendar.json"

load_dotenv(BASE_DIR / ".env")

ROUTER_MODEL = "models/gemini-3.5-flash-lite"
RERANK_MODEL = "models/gemini-3.5-flash-lite"
GEN_MODEL = "models/gemini-3.5-flash-lite"

CALENDAR_TAGS = [
    "選課", "停修", "期中考", "期末考", "放假",
    "開學", "註冊", "成績", "休退學", "畢業", "暑修", "申請",
]


class RouteDecision(BaseModel):
    intent: Literal["schedule", "regulation", "hybrid", "out_of_scope"] = Field(
        description="問題意圖分類：schedule(僅問日期/行事曆/選課時程), regulation(僅問法規/資格/規定/Q&A), hybrid(同時問時程與法規規定), out_of_scope(與大學校園/教務生活無關)"
    )
    academic_year: str = Field(default="115", description="學年度，預設 115")
    semester: str = Field(default="", description="學期：'1' 表示上學期/第1學期，'2' 表示下學期/第2學期，未指定則為空字串")
    calendar_tags: list[str] = Field(default_factory=list, description="相關的行事曆標籤，從已知標籤清單中挑選")
    keywords: list[str] = Field(default_factory=list, description="用於檢索的關鍵詞")


class RerankItem(BaseModel):
    index: int
    score: float = Field(description="0 到 10 的相關性分數，10 為最直接能回答使用者問題")


class RerankResult(BaseModel):
    scores: list[RerankItem]


@dataclass
class QueryConfig:
    use_router: bool = True
    use_hybrid: bool = True
    use_rerank: bool = True
    filter_repealed: bool = True
    top_k_retrieve: int = 15
    top_k_rerank_in: int = 10
    top_k_final: int = 3


@dataclass
class QueryResponse:
    query: str
    intent: str
    answer: str
    latency_sec: float
    calendar_hits: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    repealed_warnings: list[str] = field(default_factory=list)
    route_meta: dict[str, Any] = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return [t.strip() for t in jieba.cut_for_search(text) if t.strip() and len(t.strip()) > 0]


def _char_bigrams(text: str) -> list[str]:
    clean = re.sub(r"\s+", "", text)
    if len(clean) < 2:
        return list(clean)
    return [clean[i : i + 2] for i in range(len(clean) - 1)]


class CampusRAGService:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("缺少 GEMINI_API_KEY，請於環境變數設定")
        self.client = genai.Client(api_key=self.api_key)

        self.all_chunks: list[dict[str, Any]] = []
        self.active_chunks: list[dict[str, Any]] = []
        self.repealed_chunks: list[dict[str, Any]] = []
        self.chunk_by_id: dict[str, dict[str, Any]] = {}
        self.calendar_events: list[dict[str, Any]] = []

        self._load_data()
        self._init_indexes()

    def _load_data(self) -> None:
        with CHUNKS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                self.all_chunks.append(obj)
                self.chunk_by_id[obj["id"]] = obj
                if obj.get("status") == "repealed":
                    self.repealed_chunks.append(obj)
                else:
                    self.active_chunks.append(obj)

        with CALENDAR_PATH.open("r", encoding="utf-8") as f:
            cal_data = json.load(f)
            self.calendar_events = cal_data.get("events", [])

        for term in [
            "停修", "棄選", "雙主修", "輔系", "轉系", "抵免", "學則", "休學", "退學",
            "復學", "預選", "加退選", "校際選課", "綜合業務組", "教務處", "期中考", "期末考",
            "畢業門檻", "服務學習", "暑修", "延畢", "學分下限", "學分上限",
        ]:
            jieba.add_word(term)

    def _init_indexes(self) -> None:
        # Lightweight single active-only BM25 index (uses jieba.cut_for_search sub-word tokens)
        # Plus header bigram boost for colloquial matching — stays well under 120 MB RSS on Render Free (512 MB).
        active_texts = [c.get("embed_text") or c.get("text", "") for c in self.active_chunks]
        self.bm25_active_word = BM25Okapi([_tokenize(t) for t in active_texts])
        header_texts = [f"{c.get('law_name','')} {c.get('title','')} {c.get('article','')} {(c.get('text','')[:160])}" for c in self.active_chunks]
        self.bm25_active_char = BM25Okapi([_char_bigrams(t) for t in header_texts])

    def ensure_index_built(self) -> int:
        return len(self.all_chunks)

    def _generate_with_retry(self, model: str, contents: Any, config: types.GenerateContentConfig, max_retries: int = 4):
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                wait_s = min(15.0, 2.0 * (attempt + 1))
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait_s = min(25.0, 5.0 * (attempt + 1))
                time.sleep(wait_s)
        raise last_err if last_err else RuntimeError("Gemini API call failed")

    def classify_intent(self, query: str) -> RouteDecision:
        prompt = f"""你是靜宜大學校園助理的意圖分類路由器。請分析使用者問題並輸出 JSON：
- 若問題主要詢問具體日期、什麼時候開始/截止、放假/期中/期末/開學/選課時間表，選 "schedule"。
- 若問題主要詢問規定、辦法、資格、門檻、學分、流程、怎麼申請、Q&A，選 "regulation"。
- 若問題同時問時間與規定/限制（例如「什麼時候可以停修？有什麼限制？」），選 "hybrid"。
- 若與大學校園生活、教務、學務、選課、行事曆完全無關（例如問天氣、寫程式、聊天），選 "out_of_scope"。

可用 calendar_tags：{CALENDAR_TAGS}
使用者問題：{query}"""
        try:
            resp = self._generate_with_retry(
                model=ROUTER_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=RouteDecision,
                ),
                max_retries=2,
            )
            return RouteDecision.model_validate_json(resp.text)
        except Exception:
            has_time = bool(re.search(r"什麼時候|何時|幾號|日期|哪一天|時間|截止|開始|行事曆", query))
            has_reg = bool(re.search(r"資格|規定|限制|辦法|學分|門檻|怎麼|流程|申請|重修|抵免|補考", query))
            intent = "hybrid" if (has_time and has_reg) else ("schedule" if has_time else "regulation")
            tags = [t for t in CALENDAR_TAGS if t in query]
            sem = "1" if re.search(r"上學期|第[一1]學期|115-1|1151", query) else ("2" if re.search(r"下學期|第[二2]學期|115-2|1152", query) else "")
            return RouteDecision(intent=intent, semester=sem, calendar_tags=tags, keywords=_tokenize(query)[:6])

    def search_calendar(self, query: str, route: RouteDecision, limit: int = 8) -> list[dict[str, Any]]:
        scored: list[tuple[float, dict[str, Any]]] = []
        q_tokens = set(_tokenize(query))
        tag_set = set(route.calendar_tags)
        kw_set = set(route.keywords)

        if "退選" in query or "棄選" in query:
            tag_set.update(["停修", "選課"])
        if "放假" in query or "連假" in query or "補假" in query:
            tag_set.add("放假")
        if "期中" in query:
            tag_set.add("期中考")
        if "期末" in query:
            tag_set.add("期末考")

        for ev in self.calendar_events:
            score = 0.0
            ev_tags = set(ev.get("tags", []))
            ev_text = f"{ev.get('event', '')} {ev.get('source_title', '')}"
            if route.semester and ev.get("semester") == route.semester:
                score += 2.0
            elif route.semester and ev.get("semester") != route.semester:
                score -= 1.5

            tag_overlap = len(tag_set & ev_tags)
            score += tag_overlap * 4.0

            for tok in q_tokens | kw_set:
                if len(tok) >= 2 and tok in ev_text:
                    score += 2.5

            if score > 1.5:
                scored.append((score, ev))

        scored.sort(key=lambda x: (x[0], -len(x[1].get("event", ""))), reverse=True)
        return [item[1] for item in scored[:limit]]

    def retrieve_chunks(self, query: str, cfg: QueryConfig, exclude_calendar: bool = False) -> list[dict[str, Any]]:
        word_idx, char_idx, pool = self.bm25_active_word, self.bm25_active_char, self.active_chunks
        # Strip schedule phrasing so BM25 focuses on regulation/topic keywords
        clean_q = re.sub(r"\d{2,3}\s*學年度|[上下]學期|第[一二12]學期|什麼時候|何時|哪幾天|幾號|日期|可以申請", " ", query)
        q_use = clean_q.strip() if len(clean_q.strip()) >= 2 else query

        w_scores = word_idx.get_scores(_tokenize(q_use))
        top_w = sorted(range(len(w_scores)), key=lambda i: w_scores[i], reverse=True)[: cfg.top_k_retrieve * 2]
        word_ids = [
            pool[i]["id"] for i in top_w
            if w_scores[i] > 0 and (not exclude_calendar or pool[i].get("doc_kind") != "calendar")
        ][: cfg.top_k_retrieve]

        c_scores = char_idx.get_scores(_char_bigrams(q_use))
        top_c = sorted(range(len(c_scores)), key=lambda i: c_scores[i], reverse=True)[: cfg.top_k_retrieve * 2]
        char_ids = [
            pool[i]["id"] for i in top_c
            if c_scores[i] > 0 and (not exclude_calendar or pool[i].get("doc_kind") != "calendar")
        ][: cfg.top_k_retrieve]

        rrf_scores: dict[str, float] = {}
        k = 60.0
        for rank, cid in enumerate(word_ids):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        for rank, cid in enumerate(char_ids):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank + 1)

        for cid in list(rrf_scores.keys()):
            c = self.chunk_by_id.get(cid)
            if c and c.get("doc_kind") == "regulation":
                rrf_scores[cid] *= 1.6
            elif c and c.get("doc_kind") == "faq":
                rrf_scores[cid] *= 1.35

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[: cfg.top_k_rerank_in]
        candidates = [self.chunk_by_id[cid] for cid in ranked_ids if cid in self.chunk_by_id]

        if not cfg.use_rerank or len(candidates) <= 1:
            return candidates[: cfg.top_k_final]

        return self._rerank(query, candidates, top_k=cfg.top_k_final)

    def _rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
        cand_lines = []
        for idx, c in enumerate(candidates):
            header = c.get("law_name") or c.get("title") or ""
            art = c.get("article") or ""
            snippet = (c.get("text") or "")[:360].replace("\n", " ")
            cand_lines.append(f"[{idx}] ({c.get('doc_kind')}) {header} {art}：{snippet}")

        prompt = (
            f"請評估以下候選條文/文件與使用者問題的直接關聯度（0~10分，10分代表最能直接且精確回答問題）。\n"
            f"使用者問題：{query}\n\n候選資料：\n" + "\n".join(cand_lines)
        )
        try:
            resp = self._generate_with_retry(
                model=RERANK_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=RerankResult,
                ),
                max_retries=2,
            )
            parsed = RerankResult.model_validate_json(resp.text)
            score_map = {item.index: item.score for item in parsed.scores}
            ordered = sorted(range(len(candidates)), key=lambda i: score_map.get(i, 0.0), reverse=True)
            return [candidates[i] for i in ordered[:top_k]]
        except Exception:
            return candidates[:top_k]

    def _detect_repealed_mentions(self, query: str) -> list[str]:
        warnings = []
        seen_laws = set()
        for c in self.repealed_chunks:
            law = c.get("law_name", "")
            if law and law not in seen_laws:
                short = law.replace("靜宜大學", "")
                if ("服務學習" in query and "服務學習" in law) or (short[:4] in query):
                    seen_laws.add(law)
                    warnings.append(f"《{law}》（已公告廢止，不納入現行依據）")
        return warnings

    def answer_query(self, query: str, cfg: QueryConfig | None = None) -> QueryResponse:
        t0 = time.perf_counter()
        cfg = cfg or QueryConfig()

        if cfg.use_router:
            route = self.classify_intent(query)
        else:
            route = RouteDecision(intent="regulation")

        if route.intent == "out_of_scope":
            elapsed = round(time.perf_counter() - t0, 3)
            return QueryResponse(
                query=query,
                intent=route.intent,
                answer=(
                    "您好！我是靜宜大學個人化校園生活助理，主要協助解答校內教務法規（選課、停修、抵免、雙主修、輔系、休退學）與行事曆時程問題。\n"
                    "請問您想查詢哪一項校園規定或重要日期呢？"
                ),
                latency_sec=elapsed,
                route_meta=route.model_dump(),
            )

        cal_hits: list[dict[str, Any]] = []
        if cfg.use_router and route.intent in ("schedule", "hybrid"):
            cal_hits = self.search_calendar(query, route, limit=6)

        doc_hits: list[dict[str, Any]] = []
        if (not cfg.use_router) or route.intent in ("regulation", "hybrid") or (route.intent == "schedule" and not cal_hits):
            doc_hits = self.retrieve_chunks(query, cfg, exclude_calendar=bool(cal_hits))

        repealed_warnings = self._detect_repealed_mentions(query) if cfg.filter_repealed else []

        ctx_parts: list[str] = []
        if cal_hits:
            ctx_parts.append("【結構化行事曆事件 (calendar.json)】")
            for ev in cal_hits:
                ctx_parts.append(
                    f"- {ev.get('academic_year')}學年第{ev.get('semester')}學期 | "
                    f"{ev.get('start_date')} ~ {ev.get('end_date')} | "
                    f"{ev.get('event')} (來源：{ev.get('source_title')}, 連結：{ev.get('source_url')})"
                )

        if doc_hits:
            ctx_parts.append("\n【檢索條文與教務資料 (chunks.jsonl Top-3)】")
            for idx, c in enumerate(doc_hits, 1):
                title = c.get("law_name") or c.get("title") or "校園公開文件"
                art = c.get("article") or ""
                amend = c.get("amended_date") or c.get("publish_date") or "未標註"
                url = c.get("source_url") or ""
                ctx_parts.append(
                    f"[{idx}] 來源：{title} {art}｜修訂/發布日：{amend}｜連結：{url}\n"
                    f"內容：{c.get('text', '')}"
                )

        if repealed_warnings:
            ctx_parts.append("\n【注意】系統偵測到以下已廢止規章，請提醒使用者其已廢止：" + "、".join(repealed_warnings))

        context_str = "\n".join(ctx_parts) if ctx_parts else "（未檢索到相關公開條文或行事曆紀錄）"

        sys_prompt = """你是「靜宜大學個人化校園生活助理」。請嚴格遵守以下規則回答學生提問：
1. 僅能依據下方【參考資料】回答，禁止憑空捏造未出現在資料中的數字、日期、GPA門檻或條文。
2. 若資料中有精確日期（start_date ~ end_date），請清楚列出西元年月日與事項名稱。
3. 若參考資料不足以完整回答（例如該辦法屬於校內單一登入 km 系統內部文件），請誠實說明公開資料範圍限制，並主動提供聯絡窗口：
   「教務處綜合業務組 (04)2632-8001 分機 11111～11125（https://dorac.pu.edu.tw/）」。
4. 回答結尾必須附上清楚的來源引證，格式為：
   [來源：法規或文件名稱 條號 | 修訂/發布日 | 原始連結]
5. 使用繁體中文，語氣親切、條理分明，適合在手機 LINE 閱讀。"""

        user_prompt = f"學生問題：{query}\n\n【參考資料】\n{context_str}"

        gen_resp = self._generate_with_retry(
            model=GEN_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.1,
            ),
            max_retries=4,
        )
        answer_text = (gen_resp.text or "").strip()
        elapsed = round(time.perf_counter() - t0, 3)

        return QueryResponse(
            query=query,
            intent=route.intent,
            answer=answer_text,
            latency_sec=elapsed,
            calendar_hits=cal_hits,
            sources=[
                {
                    "id": c.get("id"),
                    "doc_kind": c.get("doc_kind"),
                    "status": c.get("status"),
                    "title": c.get("law_name") or c.get("title"),
                    "article": c.get("article", ""),
                    "amended_date": c.get("amended_date") or c.get("publish_date") or "",
                    "source_url": c.get("source_url", ""),
                    "text": c.get("text", ""),
                }
                for c in doc_hits
            ],
            repealed_warnings=repealed_warnings,
            route_meta=route.model_dump(),
        )

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhooks import MessageEvent, TextMessageContent
from pydantic import BaseModel

from rag_engine import CampusRAGService, QueryConfig

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")

rag_service: CampusRAGService | None = None
handler = WebhookHandler(LINE_CHANNEL_SECRET) if LINE_CHANNEL_SECRET else None
line_config = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN) if LINE_CHANNEL_ACCESS_TOKEN else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_service
    rag_service = CampusRAGService()
    rag_service.ensure_index_built()
    yield


app = FastAPI(title="靜宜大學個人化校園生活助理 API", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str
    use_router: bool = True
    use_hybrid: bool = True
    use_rerank: bool = True


WEB_UI_HTML = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>靜宜大學個人化校園生活助理</title>
<style>
  body { font-family: "Microsoft JhengHei", sans-serif; background: #f1f5f9; margin: 0; padding: 24px; }
  .container { max-width: 820px; margin: 0 auto; background: #fff; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,.08); overflow: hidden; }
  .header { background: #0f3d7a; color: #fff; padding: 18px 24px; }
  .header h1 { margin: 0; font-size: 20px; }
  .header p { margin: 4px 0 0 0; font-size: 13px; opacity: 0.85; }
  .presets { padding: 12px 24px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; display: flex; flex-wrap: wrap; gap: 8px; }
  .preset-btn { background: #e0ecff; color: #0b3a75; border: none; border-radius: 16px; padding: 6px 12px; font-size: 12.5px; cursor: pointer; }
  .preset-btn:hover { background: #c7ddff; }
  .chat-box { padding: 20px 24px; min-height: 360px; max-height: 520px; overflow-y: auto; }
  .msg { margin-bottom: 16px; }
  .msg.user { text-align: right; }
  .bubble { display: inline-block; max-width: 85%; padding: 10px 14px; border-radius: 10px; text-align: left; white-space: pre-wrap; line-height: 1.5; font-size: 14px; }
  .user .bubble { background: #0f3d7a; color: #fff; }
  .bot .bubble { background: #f1f5f9; color: #111; border: 1px solid #e2e8f0; }
  .meta { font-size: 12px; color: #475569; margin-top: 6px; }
  .badge { display: inline-block; background: #dbeafe; color: #1e40af; padding: 2px 8px; border-radius: 10px; font-weight: bold; margin-right: 6px; }
  .input-bar { display: flex; padding: 14px 24px; border-top: 1px solid #e2e8f0; gap: 10px; }
  input { flex: 1; padding: 10px 14px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }
  button.send { background: #0f3d7a; color: #fff; border: none; border-radius: 8px; padding: 10px 20px; font-size: 14px; cursor: pointer; }
  button.send:disabled { opacity: 0.6; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>靜宜大學個人化校園生活助理 (Intent Router + Advanced RAG)</h1>
    <p>整合 2,135 筆結構化法規/Q&A 知識塊與 151 筆 115 學年度行事曆事件</p>
  </div>
  <div class="presets">
    <button class="preset-btn" onclick="askPreset('115學年度上學期什麼時候可以申請停修？有什麼限制？')">停修時程與限制（複合查詢）</button>
    <button class="preset-btn" onclick="askPreset('大二想申請輔系需要什麼資格？')">輔系申請資格</button>
    <button class="preset-btn" onclick="askPreset('115學年度第1學期什麼時候期中考和期末考？')">期中／期末考日期</button>
    <button class="preset-btn" onclick="askPreset('轉學生或新生要怎麼辦理學分抵免？')">學分抵免辦法</button>
  </div>
  <div class="chat-box" id="chatBox"></div>
  <div class="input-bar">
    <input id="queryInput" placeholder="請輸入您的校園問題（例如：停修最多可以申請幾科？）" onkeydown="if(event.key==='Enter') sendQuery()" />
    <button class="send" id="sendBtn" onclick="sendQuery()">送出</button>
  </div>
</div>
<script>
function askPreset(text) {
  document.getElementById('queryInput').value = text;
  sendQuery();
}
function appendMsg(role, text, metaHtml='') {
  const box = document.getElementById('chatBox');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = '<div class="bubble"></div>' + (metaHtml ? '<div class="meta">' + metaHtml + '</div>' : '');
  div.querySelector('.bubble').textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}
async function sendQuery() {
  const inp = document.getElementById('queryInput');
  const btn = document.getElementById('sendBtn');
  const q = inp.value.trim();
  if (!q) return;
  inp.value = '';
  btn.disabled = true;
  appendMsg('user', q);
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: q})
    });
    const data = await res.json();
    const srcCount = (data.sources || []).length;
    const calCount = (data.calendar_hits || []).length;
    const meta = `<span class="badge">意圖: ${data.intent}</span> 耗時: ${data.latency_sec}s ｜ 行事曆命中: ${calCount} 筆 ｜ 條文引用: ${srcCount} 筆`;
    appendMsg('bot', data.answer, meta);
  } catch (e) {
    appendMsg('bot', '請求失敗：' + e);
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return WEB_UI_HTML


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "chunks_indexed": rag_service.ensure_index_built() if rag_service else 0,
        "calendar_events": len(rag_service.calendar_events) if rag_service else 0,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "line_configured": bool(LINE_CHANNEL_SECRET and LINE_CHANNEL_ACCESS_TOKEN),
    }


@app.post("/api/chat")
async def chat_api(req: ChatRequest):
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not initialized")
    cfg = QueryConfig(
        use_router=req.use_router,
        use_hybrid=req.use_hybrid,
        use_rerank=req.use_rerank,
    )
    res = await asyncio.to_thread(rag_service.answer_query, req.query, cfg)
    return JSONResponse({
        "query": res.query,
        "intent": res.intent,
        "answer": res.answer,
        "latency_sec": res.latency_sec,
        "calendar_hits": res.calendar_hits,
        "sources": res.sources,
        "repealed_warnings": res.repealed_warnings,
        "route_meta": res.route_meta,
    })


@app.post("/callback")
async def line_callback(request: Request, x_line_signature: str = Header(default="")):
    if handler is None or line_config is None:
        raise HTTPException(status_code=500, detail="LINE Bot 憑證未設定")
    body = (await request.body()).decode("utf-8")
    try:
        events = handler.parser.parse(body, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid LINE signature")

    for event in events:
        if isinstance(event, MessageEvent) and isinstance(event.message, TextMessageContent):
            user_text = event.message.text.strip()
            res = await asyncio.to_thread(rag_service.answer_query, user_text)
            reply_text = res.answer[:4900]
            with ApiClient(line_config) as api_client:
                messaging_api = MessagingApi(api_client)
                messaging_api.reply_message(
                    ReplyMessageRequest(
                        reply_token=event.reply_token,
                        messages=[TextMessage(text=reply_text)],
                    )
                )
    return "OK"

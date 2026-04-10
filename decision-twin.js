#!/usr/bin/env node
/**
 * Decision Twin MVP — Node.js single-file server
 *
 * 起動方法: node ~/Desktop/decision-twin.js
 * 必要条件: Node.js 18+、Ollama が起動中 (ollama pull qwen3)
 *
 * ブラウザが自動で開きます → http://127.0.0.1:7432
 * 終了: Ctrl+C
 */

'use strict';

const http = require('http');
const { exec } = require('child_process');

const PORT = 7432;

// ── Prompts ───────────────────────────────────────────────────────────────────

const STRUCTURE_SYSTEM = `あなたは意思決定分析の専門家です。ユーザーの状況から以下の5要素を抽出し、必ず下記のJSON形式「のみ」で返してください。説明やコメントは不要です。

{
  "goal": "達成したいこと（1〜2文）",
  "constraint": "制約・条件（1〜2文）",
  "resource": "使える資源・強み（1〜2文）",
  "risk": "主なリスク（1〜2文）",
  "uncertainty": "不確実性・わからないこと（1〜2文）"
}`;

const BRANCH_SYSTEM = `あなたは意思決定分析の専門家です。与えられたコンテキストをもとに3つの戦略を生成し、必ず下記のJSON形式「のみ」で返してください。説明やコメントは不要です。

{
  "A": {
    "label": "保守（安全）",
    "summary": "戦略の概要（1〜2文）",
    "state_3m": "3ヶ月後の状態（1〜2文）",
    "success": ["成功条件1", "成功条件2", "成功条件3"],
    "failure": ["失敗条件1", "失敗条件2", "失敗条件3"],
    "first_action": "最初に取るべき具体的な行動（1文）"
  },
  "B": {
    "label": "バランス",
    "summary": "...",
    "state_3m": "...",
    "success": ["...", "...", "..."],
    "failure": ["...", "...", "..."],
    "first_action": "..."
  },
  "C": {
    "label": "攻め",
    "summary": "...",
    "state_3m": "...",
    "success": ["...", "...", "..."],
    "failure": ["...", "...", "..."],
    "first_action": "..."
  }
}`;

const RECOMMEND_SYSTEM = `あなたは意思決定分析の専門家です。3つの戦略を比較し条件付き推奨を提示してください。必ず下記のJSON形式「のみ」で返してください。説明やコメントは不要です。

{
  "choice": "A",
  "condition": "〜の状況であれば（推奨の前提条件）",
  "rationale": "なぜこの戦略が最適か（2〜3文）"
}`;

const ACTION_SYSTEM = `あなたは実行計画の専門家です。推奨された戦略をもとに、次の7日間で実行できる具体的な行動計画を作成してください。必ず下記のJSON形式「のみ」で返してください。説明やコメントは不要です。

{
  "theme": "この7日間の実行テーマ（1文）",
  "actions": [
    {
      "day": "Day 1",
      "title": "行動のタイトル",
      "detail": "具体的に何をするか（1〜2文）",
      "action_type": "think|write|research|contact|build|test",
      "risk": "low|medium|high"
    },
    {
      "day": "Day 2",
      "title": "行動のタイトル",
      "detail": "具体的に何をするか（1〜2文）",
      "action_type": "think|write|research|contact|build|test",
      "risk": "low|medium|high"
    },
    {
      "day": "Day 3",
      "title": "行動のタイトル",
      "detail": "具体的に何をするか（1〜2文）",
      "action_type": "think|write|research|contact|build|test",
      "risk": "low|medium|high"
    },
    {
      "day": "Day 4",
      "title": "行動のタイトル",
      "detail": "具体的に何をするか（1〜2文）",
      "action_type": "think|write|research|contact|build|test",
      "risk": "low|medium|high"
    },
    {
      "day": "Day 5",
      "title": "行動のタイトル",
      "detail": "具体的に何をするか（1〜2文）",
      "action_type": "think|write|research|contact|build|test",
      "risk": "low|medium|high"
    }
  ],
  "first_commitment": "今すぐ10分以内にできる最初の一歩（1文）"
}`;

// ── LLM helpers ───────────────────────────────────────────────────────────────

async function callOllama(system, user, model, baseUrl) {
  const url = baseUrl.replace(/\/$/, '') + '/api/chat';
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content: user },
      ],
      stream: false,
      format: 'json',
    }),
  });

  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    throw new Error(
      e.error ||
      `Ollama エラー ${res.status} — モデル "${model}" が見つかりません。` +
      `\n  → ollama pull ${model} を実行してから再試行してください。`
    );
  }

  const d = await res.json();
  return d.message?.content ?? '';
}

function extractJSON(text) {
  let s = text.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  s = s.replace(/```(?:json)?\s*/gi, '').replace(/```/g, '');
  const m = s.match(/\{[\s\S]*\}/);
  if (!m) throw new Error('JSONの解析に失敗しました。モデルの出力: ' + s.slice(0, 300));

  const candidate = m[0];

  try {
    return JSON.parse(candidate);
  } catch (_) {}

  const repaired = candidate
    .replace(/,(\s*[}\]])/g, '$1')
    .replace(/"([^"\n]+)"(\s+)(")/g, '"$1":$2$3')
    .replace(/"([^"\n]+)"(\s+)(\{)/g, '"$1":$2$3')
    .replace(/"([^"\n]+)"(\s+)(\[)/g, '"$1":$2$3')
    .replace(/:\s*'([^']*)'/g, ': "$1"')
    .replace(/([{,]\s*)'([^']+)'(\s*:)/g, '$1"$2"$3');

  try {
    return JSON.parse(repaired);
  } catch (e) {
    throw new Error('JSONの解析に失敗しました: ' + e.message + '\n出力: ' + candidate.slice(0, 300));
  }
}

// ── Embedded HTML (served at /) ───────────────────────────────────────────────

const HTML = /* html */`<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Decision Twin — 意思決定分析</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Helvetica Neue', Arial, 'Hiragino Sans', 'Hiragino Kaku Gothic ProN', Meiryo, sans-serif;
    background: #0f1117; color: #e2e8f0; min-height: 100vh; padding: 24px;
  }
  h1 {
    text-align:center; font-size:1.6rem; font-weight:700; letter-spacing:.05em;
    color:#f8fafc; margin-bottom:6px;
  }
  .subtitle {
    text-align:center; font-size:.82rem; color:#64748b; margin-bottom:28px; letter-spacing:.02em;
  }

  .api-section {
    max-width:680px; margin:0 auto 24px; background:#1e2330;
    border:1px solid #2d3448; border-radius:10px; padding:14px 16px;
    display:flex; gap:10px; align-items:center; flex-wrap:wrap;
  }
  .api-section label {
    font-size:.78rem; color:#94a3b8; white-space:nowrap; flex-shrink:0;
  }
  .api-section input {
    flex:1; background:#111827; border:1px solid #374151; border-radius:6px;
    color:#e2e8f0; font-size:.82rem; padding:6px 10px;
    font-family:'Courier New',monospace; min-width:60px;
  }
  .api-section input:focus { outline:none; border-color:#6366f1; }

  .input-section { max-width:680px; margin:0 auto 28px; }
  .input-section label {
    display:block; font-size:.85rem; color:#94a3b8; margin-bottom:8px; font-weight:500;
  }
  textarea {
    width:100%; height:130px; background:#1e2330; border:1px solid #2d3448;
    border-radius:10px; color:#e2e8f0; font-size:.95rem; padding:14px 16px;
    resize:vertical; font-family:inherit; line-height:1.6;
  }
  textarea:focus {
    outline:none; border-color:#6366f1; box-shadow:0 0 0 2px rgba(99,102,241,.2);
  }

  .analyze-btn {
    display:block; margin:14px auto 0; padding:12px 36px;
    background:linear-gradient(135deg,#6366f1 0%,#8b5cf6 100%);
    color:#fff; border:none; border-radius:8px; font-size:.95rem;
    font-weight:600; cursor:pointer; letter-spacing:.04em;
    transition:opacity .2s, transform .1s;
  }
  .analyze-btn:hover { opacity:.9; transform:translateY(-1px); }
  .analyze-btn:active { transform:translateY(0); }
  .analyze-btn:disabled { opacity:.45; cursor:not-allowed; transform:none; }

  .status-bar {
    max-width:680px; margin:0 auto 20px; display:none;
    align-items:center; gap:12px;
  }
  .spinner {
    width:18px; height:18px; border:2px solid #374151;
    border-top-color:#6366f1; border-radius:50%;
    animation:spin .7s linear infinite; flex-shrink:0;
  }
  @keyframes spin { to { transform:rotate(360deg); } }
  .status-text { font-size:.85rem; color:#94a3b8; }

  .error-box {
    max-width:680px; margin:0 auto 20px; background:#2a1a1a;
    border:1px solid #7f1d1d; border-radius:8px; padding:12px 16px;
    font-size:.85rem; color:#fca5a5; display:none; white-space:pre-wrap;
  }

  .section-hdr {
    font-size:.75rem; font-weight:600; text-transform:uppercase;
    letter-spacing:.1em; color:#64748b; margin-bottom:12px;
  }

  /* Context */
  .context-section { max-width:960px; margin:0 auto 28px; display:none; }
  .context-grid { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; }
  .context-card {
    background:#1e2330; border:1px solid #2d3448; border-radius:8px; padding:10px 12px;
  }
  .ctx-label {
    font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em;
    color:#6366f1; margin-bottom:6px;
  }
  .context-card p { font-size:.8rem; color:#cbd5e1; line-height:1.5; }

  /* Routes */
  .routes-section { max-width:1100px; margin:0 auto 28px; display:none; }
  .routes-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
  .route-card {
    background:#1e2330; border:1px solid #2d3448; border-radius:12px;
    padding:20px; display:flex; flex-direction:column; gap:14px;
  }
  .route-card.conservative { border-top:3px solid #10b981; }
  .route-card.balanced { border-top:3px solid #6366f1; }
  .route-card.aggressive { border-top:3px solid #f59e0b; }
  .route-header { display:flex; align-items:center; gap:10px; }
  .route-badge {
    width:28px; height:28px; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    font-size:.85rem; font-weight:700; flex-shrink:0;
  }
  .conservative .route-badge { background:#064e3b; color:#6ee7b7; }
  .balanced .route-badge { background:#312e81; color:#a5b4fc; }
  .aggressive .route-badge { background:#78350f; color:#fcd34d; }
  .route-title { font-size:.95rem; font-weight:700; color:#f1f5f9; }
  .route-subtitle { font-size:.75rem; color:#64748b; }
  .route-summary {
    font-size:.85rem; color:#cbd5e1; line-height:1.6;
    border-left:3px solid #2d3448; padding-left:10px;
  }
  .route-block h4 {
    font-size:.7rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.08em; color:#475569; margin-bottom:6px;
  }
  .route-block ul { list-style:none; display:flex; flex-direction:column; gap:4px; }
  .route-block li {
    font-size:.8rem; color:#cbd5e1; line-height:1.45; padding-left:14px; position:relative;
  }
  .route-block li::before { content:'·'; position:absolute; left:2px; color:#475569; }
  .success-block li::before { color:#10b981; }
  .failure-block li::before { color:#ef4444; }
  .first-action {
    background:#111827; border-radius:6px; padding:10px 12px;
    font-size:.82rem; color:#e2e8f0; line-height:1.5;
  }
  .first-action-label {
    font-size:.68rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.08em; color:#64748b; margin-bottom:4px;
  }

  /* Recommendation */
  .recommendation-section { max-width:960px; margin:0 auto 28px; display:none; }
  .recommendation-card {
    background:linear-gradient(135deg,#1e2330 0%,#1a1f2e 100%);
    border:1px solid #4338ca; border-radius:12px; padding:24px 28px;
  }
  .recommendation-badge {
    display:inline-flex; align-items:center; gap:6px; background:#312e81;
    color:#a5b4fc; border-radius:20px; padding:4px 12px;
    font-size:.78rem; font-weight:700; margin-bottom:12px;
  }
  .recommendation-text {
    font-size:1rem; color:#f1f5f9; line-height:1.7; font-weight:500;
  }
  .recommendation-reason {
    margin-top:10px; font-size:.85rem; color:#94a3b8; line-height:1.6;
  }

  /* Action plan */
  .action-section { max-width:960px; margin:0 auto 40px; display:none; }
  .action-card {
    background:#1e2330; border:1px solid #2d3448; border-radius:12px; padding:24px 28px;
  }
  .action-theme {
    font-size:1rem; font-weight:700; color:#f8fafc; margin-bottom:16px;
  }
  .action-list {
    display:flex; flex-direction:column; gap:12px;
  }
  .action-item {
    background:#111827; border:1px solid #2d3448; border-radius:10px;
    padding:14px 16px;
  }
  .action-meta {
    display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:8px;
  }
  .action-day {
    font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
    color:#a5b4fc; background:#312e81; padding:3px 8px; border-radius:999px;
  }
  .action-type, .action-risk {
    font-size:.7rem; color:#94a3b8; border:1px solid #374151;
    padding:2px 8px; border-radius:999px;
  }
  .action-title {
    font-size:.9rem; font-weight:700; color:#f1f5f9; margin-bottom:6px;
  }
  .action-detail {
    font-size:.82rem; line-height:1.6; color:#cbd5e1;
  }
  .first-commitment {
    margin-top:18px; background:#0f172a; border:1px solid #334155;
    border-radius:10px; padding:14px 16px;
  }
  .first-commitment-label {
    font-size:.68rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em;
    color:#64748b; margin-bottom:6px;
  }
  .first-commitment-text {
    font-size:.86rem; color:#e2e8f0; line-height:1.6;
  }

  @media(max-width:700px) {
    .routes-grid { grid-template-columns:1fr; }
    .context-grid { grid-template-columns:repeat(2,1fr); }
  }
</style>
</head>
<body>

<h1>Decision Twin</h1>
<p class="subtitle">意思決定の構造化分析 &amp; 戦略比較</p>

<div class="api-section">
  <label for="ollamaUrl">Ollama URL</label>
  <input type="text" id="ollamaUrl" value="http://127.0.0.1:11434">
  <label for="modelName" style="margin-left:12px">モデル</label>
  <input type="text" id="modelName" value="qwen3" style="max-width:120px">
</div>

<div class="input-section">
  <label for="decisionInput">直面している意思決定について、自由に記述してください</label>
  <textarea id="decisionInput" placeholder="例：スタートアップを始めようと思います。副業でAIサービスを作ることを考えていますが、時間は週10時間しか取れません..."></textarea>
  <button class="analyze-btn" id="analyzeBtn" onclick="runAnalysis()">分析する</button>
</div>

<div class="status-bar" id="statusBar">
  <div class="spinner"></div>
  <span class="status-text" id="statusText">分析中...</span>
</div>
<div class="error-box" id="errorBox"></div>

<div class="context-section" id="contextSection">
  <div class="section-hdr">構造化コンテキスト</div>
  <div class="context-grid" id="contextGrid"></div>
</div>

<div class="routes-section" id="routesSection">
  <div class="section-hdr">戦略比較</div>
  <div class="routes-grid" id="routesGrid"></div>
</div>

<div class="recommendation-section" id="recommendationSection">
  <div class="section-hdr">推奨</div>
  <div id="recommendationCard"></div>
</div>

<div class="action-section" id="actionSection">
  <div class="section-hdr">7日間の実行プラン</div>
  <div id="actionCard"></div>
</div>

<script>
const ollamaInput = document.getElementById('ollamaUrl');
const modelInput = document.getElementById('modelName');

ollamaInput.value = localStorage.getItem('dt_ollama_url') || 'http://127.0.0.1:11434';
modelInput.value = localStorage.getItem('dt_ollama_model') || 'qwen3';

ollamaInput.addEventListener('input', () => localStorage.setItem('dt_ollama_url', ollamaInput.value));
modelInput.addEventListener('input', () => localStorage.setItem('dt_ollama_model', modelInput.value));

function setStatus(msg) {
  document.getElementById('statusText').textContent = msg;
}

function showError(msg) {
  const e = document.getElementById('errorBox');
  e.textContent = msg;
  e.style.display = 'block';
}

function hideError() {
  document.getElementById('errorBox').style.display = 'none';
}

function esc(s) {
  return String(s || '')
    .replace(/&/g,'&amp;')
    .replace(/</g,'&lt;')
    .replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;')
    .replace(/'/g,'&#39;');
}

function renderContext(ctx) {
  const labels = {
    goal: 'ゴール',
    constraint: '制約',
    resource: '資源',
    risk: 'リスク',
    uncertainty: '不確実性'
  };

  document.getElementById('contextGrid').innerHTML = Object.entries(labels).map(([k, l]) =>
    '<div class="context-card"><div class="ctx-label">' + l + '</div><p>' + esc(ctx[k] || '—') + '</p></div>'
  ).join('');

  document.getElementById('contextSection').style.display = 'block';
}

function renderRoutes(branches) {
  const cfgs = {
    A: { cls:'conservative' },
    B: { cls:'balanced' },
    C: { cls:'aggressive' }
  };

  document.getElementById('routesGrid').innerHTML = Object.entries(branches).map(([key, r]) => {
    const c = cfgs[key] || { cls:'balanced' };
    return ''
      + '<div class="route-card ' + c.cls + '">'
      +   '<div class="route-header"><div class="route-badge">' + key + '</div>'
      +   '<div><div class="route-title">' + esc(r.label) + '</div>'
      +   '<div class="route-subtitle">ルート ' + key + '</div></div></div>'
      +   '<div class="route-summary">' + esc(r.summary) + '</div>'
      +   '<div class="route-block"><h4>3ヶ月後の状態</h4>'
      +   '<p style="font-size:.82rem;color:#94a3b8;line-height:1.5">' + esc(r.state_3m) + '</p></div>'
      +   '<div class="route-block success-block"><h4>✓ 成功条件</h4><ul>'
      +     (r.success || []).map(s => '<li>' + esc(s) + '</li>').join('')
      +   '</ul></div>'
      +   '<div class="route-block failure-block"><h4>✗ 失敗条件</h4><ul>'
      +     (r.failure || []).map(f => '<li>' + esc(f) + '</li>').join('')
      +   '</ul></div>'
      +   '<div><div class="first-action-label">最初のアクション</div>'
      +   '<div class="first-action">' + esc(r.first_action) + '</div></div>'
      + '</div>';
  }).join('');

  document.getElementById('routesSection').style.display = 'block';
}

function renderRecommendation(rec, branches) {
  const label = branches[rec.choice]?.label || rec.choice;
  const colors = { A:'#10b981', B:'#6366f1', C:'#f59e0b' };
  const col = colors[rec.choice] || '#6366f1';

  document.getElementById('recommendationCard').innerHTML =
    '<div class="recommendation-card">'
    + '<div class="recommendation-badge"><span>推奨</span>'
    + '<span style="color:' + col + ';font-size:1rem">' + esc(rec.choice) + '：' + esc(label) + '</span></div>'
    + '<div class="recommendation-text">' + esc(rec.condition) + '、ルート ' + esc(rec.choice) + '（' + esc(label) + '）が最適です。</div>'
    + '<div class="recommendation-reason">' + esc(rec.rationale) + '</div>'
    + '</div>';

  document.getElementById('recommendationSection').style.display = 'block';
}

function renderActionPlan(plan) {
  const html = ''
    + '<div class="action-card">'
    +   '<div class="action-theme">' + esc(plan.theme || '実行テーマ') + '</div>'
    +   '<div class="action-list">'
    +     (plan.actions || []).map(a =>
            '<div class="action-item">'
          +   '<div class="action-meta">'
          +     '<span class="action-day">' + esc(a.day) + '</span>'
          +     '<span class="action-type">' + esc(a.action_type || 'task') + '</span>'
          +     '<span class="action-risk">risk: ' + esc(a.risk || 'low') + '</span>'
          +   '</div>'
          +   '<div class="action-title">' + esc(a.title) + '</div>'
          +   '<div class="action-detail">' + esc(a.detail) + '</div>'
          + '</div>'
          ).join('')
    +   '</div>'
    +   '<div class="first-commitment">'
    +     '<div class="first-commitment-label">今すぐやること</div>'
    +     '<div class="first-commitment-text">' + esc(plan.first_commitment) + '</div>'
    +   '</div>'
    + '</div>';

  document.getElementById('actionCard').innerHTML = html;
  document.getElementById('actionSection').style.display = 'block';
}

let savedBranches = null;

async function runAnalysis() {
  hideError();

  const input = document.getElementById('decisionInput').value.trim();
  if (!input) {
    showError('意思決定の内容を入力してください。');
    return;
  }

  document.getElementById('contextSection').style.display = 'none';
  document.getElementById('routesSection').style.display = 'none';
  document.getElementById('recommendationSection').style.display = 'none';
  document.getElementById('actionSection').style.display = 'none';
  savedBranches = null;

  const btn = document.getElementById('analyzeBtn');
  const bar = document.getElementById('statusBar');

  btn.disabled = true;
  bar.style.display = 'flex';
  setStatus('ステップ 1/4 — 状況を構造化しています...');

  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input,
        model: modelInput.value.trim() || 'qwen3',
        ollamaUrl: ollamaInput.value.trim() || 'http://127.0.0.1:11434',
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buf += decoder.decode(value, { stream: true });
      const parts = buf.split('\\n\\n');
      buf = parts.pop();

      for (const part of parts) {
        if (!part.startsWith('data: ')) continue;
        const msg = JSON.parse(part.slice(6));

        if (msg.type === 'context') {
          setStatus('ステップ 2/4 — 戦略を生成しています...');
          renderContext(msg.data);
        } else if (msg.type === 'branches') {
          setStatus('ステップ 3/4 — 推奨を生成しています...');
          savedBranches = msg.data;
          renderRoutes(msg.data);
        } else if (msg.type === 'rec') {
          setStatus('ステップ 4/4 — 実行プランを作成しています...');
          renderRecommendation(msg.data, savedBranches || {});
        } else if (msg.type === 'action_plan') {
          setStatus('完了しました。');
          renderActionPlan(msg.data);
        } else if (msg.type === 'error') {
          throw new Error(msg.data.message);
        }
      }
    }
  } catch (err) {
    showError('エラー: ' + err.message);
  } finally {
    bar.style.display = 'none';
    btn.disabled = false;
  }
}

document.getElementById('decisionInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) runAnalysis();
});
</script>
</body>
</html>`;

// ── HTTP Server ───────────────────────────────────────────────────────────────

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && (req.url === '/' || req.url === '/index.html')) {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(HTML);
    return;
  }

  if (req.method === 'POST' && req.url === '/api/analyze') {
    let body = '';
    req.on('data', chunk => { body += chunk; });

    req.on('end', async () => {
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
      });

  function send(type, data) {
    res.write('data: ' + JSON.stringify({ type, data }) + '\n\n');
  }



      try {
        const { input, model = 'qwen3', ollamaUrl = 'http://127.0.0.1:11434' } = JSON.parse(body);
        if (!input) throw new Error('input は必須です');

        console.log('[1/4] 構造化中...');
        const structText = await callOllama(STRUCTURE_SYSTEM, input, model, ollamaUrl);
        const context = extractJSON(structText);
        send('context', context);

        console.log('[2/4] 戦略生成中...');
        const ctxSummary =
          `ゴール：${context.goal}\n制約：${context.constraint}\n` +
          `資源：${context.resource}\nリスク：${context.risk}\n不確実性：${context.uncertainty}`;

        const branchText = await callOllama(
          BRANCH_SYSTEM,
          `元の状況：
${input}

構造化コンテキスト：
${ctxSummary}`,
          model,
          ollamaUrl
        );
        const branches = extractJSON(branchText);
        send('branches', branches);

        console.log('[3/4] 推奨生成中...');
        const bSummary = Object.entries(branches)
          .map(([k, v]) => `ルート${k}（${v.label}）：${v.summary}`)
          .join('\n');

        const recText = await callOllama(
          RECOMMEND_SYSTEM,
          `元の状況：
${input}

構造化コンテキスト：
${ctxSummary}

戦略概要：
${bSummary}`,
          model,
          ollamaUrl
        );
        const rec = extractJSON(recText);
        send('rec', rec);

        console.log('[4/4] 実行プラン生成中...');
        const chosen = branches[rec.choice];
        const actionText = await callOllama(
          ACTION_SYSTEM,
          `元の状況：
${input}

構造化コンテキスト：
${ctxSummary}

推奨ルート：
${rec.choice}（${chosen?.label || '不明'}）

推奨条件：
${rec.condition}

推奨理由：
${rec.rationale}

推奨ルートの概要：
${chosen?.summary || ''}

最初のアクション：
${chosen?.first_action || ''}

次の7日間で実行できる具体的な計画を作ってください。`,
          model,
          ollamaUrl
        );
        const actionPlan = extractJSON(actionText);
        send('action_plan', actionPlan);

        send('done', {});
        console.log('[完了]');
      } catch (err) {
        console.error('[エラー]', err.message);
        send('error', { message: err.message });
      }

      res.end();
    });
    return;
  }

  res.writeHead(404);
  res.end('Not found');
});

server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`\\n[エラー] ポート ${PORT} は既に使用中です。`);
    console.error('他のプロセスを終了してから再試行してください。');
    console.error(`  例: lsof -ti:${PORT} | xargs kill\\n`);
  } else {
    console.error('[エラー]', err.message);
  }
  process.exit(1);
});

server.listen(PORT, '127.0.0.1', () => {
  const url = `http://127.0.0.1:${PORT}`;
  console.log('\\nDecision Twin が起動しました');
  console.log(`URL: ${url}`);
  console.log('終了するには Ctrl+C を押してください\\n');
  exec(`open "${url}"`);
});

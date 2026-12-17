// 画面: 質問 → 答え → 根拠の条を開く。live はサーバーの /api/ask、demo は demo-data.js の記録を出す。
"use strict";

const LIVE_EXAMPLES = [
  "試用期間中に解雇されることはありますか",
  "年次有給休暇は入社後いつ、何日もらえますか",
  "副業をするとき会社に何をする必要がありますか",
  "社員食堂のメニューは誰が決めますか",
];

const STATUS = {
  answered: { text: "答えました", cls: "ok" },
  not_found: { text: "書いていません", cls: "none" },
  unverified: { text: "根拠を確かめられません", cls: "warn" },
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

function highlighted(text, span) {
  // 原文の引用した所に印を付ける (span は原文の文字の位置)。innerHTML を使わず組み立てる
  const pre = el("div", "source-text");
  if (!span) {
    pre.textContent = text;
    return pre;
  }
  pre.append(document.createTextNode(text.slice(0, span[0])));
  pre.append(el("mark", "", text.slice(span[0], span[1])));
  pre.append(document.createTextNode(text.slice(span[1])));
  return pre;
}

const GROUPS = [
  { key: "ok", title: "答えられた例" },
  { key: "stop", title: "答えなかった例" },
  { key: "fail", title: "失敗の例" },
];

function render(data, note) {
  const root = $("result");
  root.replaceChildren();
  const card = el("article", "card");
  const s = STATUS[data.status] || { text: data.status, cls: "warn" };
  const head = el("div", "card-head");
  head.append(el("span", `badge ${s.cls}`, s.text));
  if (note) head.append(el("span", "recorded", note));
  card.append(head);
  if (data.group === "fail") {
    card.append(el("p", "failure", "失敗の例: 書いていない事に答えました。引用は原文どおりですが、答えの根拠になっていません"));
  }
  card.append(el("p", "question", `Q. ${data.question}`));
  card.append(el("p", "answer", data.answer));
  if ((data.dropped || []).some((d) => d.reason === "partly_verified")) {
    card.append(el("p", "caution", "引用の一部は原文に無かったため、原文に在る文だけを根拠に出しています。答えの文は確かめていません。"));
  }

  if (data.citations && data.citations.length) {
    card.append(el("h2", "", "根拠"));
    data.citations.forEach((c, i) => {
      const box = el("div", "cite");
      box.append(el("div", "cite-label", c.label));
      box.append(el("blockquote", "", c.quote));
      const src = data.sources[c.chunk_id];
      if (src) {
        const det = el("details", "source");
        if (i === 0) det.open = true;
        det.append(el("summary", "", `${src.label} の原文を開く`));
        det.append(highlighted(src.text, c.span));
        box.append(det);
      }
      card.append(box);
    });
  }

  if (data.dropped && data.dropped.length) {
    const det = el("details", "dropped");
    det.append(el("summary", "", `原文に無かったので出さなかった引用 ${data.dropped.length} 件`));
    data.dropped.forEach((c) => {
      det.append(el("blockquote", "", `${c.label || "(番号の誤り)"}「${c.quote}」`));
    });
    card.append(det);
  }

  if (data.retrieved && data.retrieved.length) {
    const det = el("details", "retrieved");
    det.append(el("summary", "", `検索で拾った抜粋 ${data.retrieved.length} 件`));
    const ol = el("ol");
    data.retrieved.forEach((r) => ol.append(el("li", "", r.label)));
    det.append(ol);
    card.append(det);
  }
  root.append(card);
}

function examples(list, onPick) {
  const box = $("examples");
  box.replaceChildren();
  list.forEach((q) => {
    const b = el("button", "chip", q);
    b.type = "button";
    b.addEventListener("click", () => onPick(q));
    box.append(b);
  });
}

function groupedExamples(items, onPick) {
  const box = $("examples");
  box.replaceChildren();
  GROUPS.forEach((g) => {
    const list = items.filter((d) => d.group === g.key);
    if (!list.length) return;
    const sec = el("div", `group group-${g.key}`);
    sec.append(el("h3", "group-title", g.title));
    const row = el("div", "group-chips");
    list.forEach((d) => {
      const b = el("button", "chip", d.question);
      b.type = "button";
      b.addEventListener("click", () => onPick(d));
      row.append(b);
    });
    sec.append(row);
    box.append(sec);
  });
}

async function askLive(q) {
  const go = $("go");
  go.disabled = true;
  go.textContent = "考え中…";
  $("result").replaceChildren(el("p", "loading", "検索して、手元の LLM が答えを書いています (数十秒かかることがあります)"));
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    render(data);
  } catch (e) {
    $("result").replaceChildren(el("p", "error", `失敗しました: ${e.message}`));
  } finally {
    go.disabled = false;
    go.textContent = "聞く";
  }
}

function startDemo() {
  const demo = window.KISOKU_DEMO;
  const banner = $("banner");
  banner.hidden = false;
  banner.textContent =
    `採点の記録 (${demo.meta.date}・${demo.meta.chat_model}) から選んだ ${demo.items.length} 問です。` +
    "出力の文は直していません。全部の問いの結果は eval/ にあります。";
  $("ask").hidden = true;
  const show = (d) => render(d, "記録した答え");
  groupedExamples(demo.items, show);
  show(demo.items[0]);
}

if (window.KISOKU_MODE === "demo") {
  startDemo();
} else {
  examples(LIVE_EXAMPLES, (q) => {
    $("q").value = q;
    askLive(q);
  });
  $("ask").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = $("q").value.trim();
    if (q) askLive(q);
  });
}

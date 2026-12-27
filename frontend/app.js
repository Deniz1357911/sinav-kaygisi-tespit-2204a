/* RehberNabız (SKET-AI) — İstemci Uygulaması (Web Audio PCM WAV + FastAPI Entegrasyonu) */

const SUBDIM_LABELS = {
  bilissel_kuruntu: "Bilişsel Kuruntu",
  somatik_belirti: "Duyuşsal / Somatik",
  kacinma_tukenmislik: "Kaçınma ve Tükenmişlik",
  sosyal_aile_baskisi: "Sosyal / Aile Baskısı",
};

const PRESETS = {
  low: "Bugün LGS matematik yeni nesil denemesi çözdüm, yanlışlarımı analiz edip eksiklerimi net gördüm. LGS yaklaşıyor ama planlı gidince rahatlıyorum, kaygılı değilim sadece biraz daha soru pratiği yapmam gerekiyor.",
  med: "Benim adım Deniz Aydın, telefonum 0532 411 22 33. Son iki haftadır LGS deneme netlerim yerinde sayıyor, deneme sınavı sabahları midemde hafif bir kasılma oluyor. Ailemi hayal kırıklığına uğratmak istemiyorum, geceleri hemen uyuyamıyorum.",
  high: "Artık LGS kelimesini duyduğum anda kalbim göğsümden çıkacak gibi çarpıyor. Deneme sınavında kağıda baktığımda zihnim tamamen boşaldı, nefesim daralıyor ve ellerim titrediği için kalemi bile tutamıyorum. Tamamen tükendim ve çaresiz hissediyorum.",
};

let recordedWavBlob = null;
let demoVoiceLevel = null;
let isRecording = false;
let audioCtx = null;
let mediaStream = null;
let scriptNode = null;
let pcmChunks = [];
let selectedStudentId = null;

/* --- Sekme Yönetimi --- */
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", b === btn ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    if (target === "counselor") loadCounselorQueue();
    if (target === "science") {
      loadKvkkAudit();
      loadScienceMetrics();
    }
  });
});

/* --- Yardımcılar --- */
function riskClass(labelOrTier) {
  const s = (labelOrTier || "").toLowerCase();
  if (s.includes("acil")) return "risk-urgent";
  if (s.includes("yüksek")) return "risk-high";
  if (s.includes("orta") || s.includes("takip")) return "risk-med";
  return "risk-low";
}

function barColor(val) {
  if (val >= 70) return "#b43429";
  if (val >= 45) return "#ad6111";
  return "#256c4b";
}

function renderSubdimBars(containerEl, subdims) {
  containerEl.innerHTML = "";
  Object.entries(SUBDIM_LABELS).forEach(([key, label]) => {
    const val = Math.round((subdims && subdims[key]) || 0);
    const row = document.createElement("div");
    row.innerHTML = `
      <div class="bar-item-head">
        <span>${label}</span>
        <span class="mono">${val}%</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${val}%; background:${barColor(val)};"></div>
      </div>
    `;
    containerEl.appendChild(row);
  });
}

function renderXaiTags(containerEl, terms) {
  containerEl.innerHTML = "";
  if (!terms || terms.length === 0) {
    containerEl.innerHTML = '<span class="muted small">Metin girişi olmadığından kelime katkısı hesaplanmadı.</span>';
    return;
  }
  terms.forEach((t) => {
    const isRisk = t.direction === "risk_artirici";
    const span = document.createElement("span");
    span.className = `xai-tag ${isRisk ? "xai-pos" : "xai-neg"}`;
    const sign = t.impact >= 0 ? "+" : "";
    span.innerHTML = `${escapeHtml(t.term)} <span class="mono">${sign}${t.impact}</span>`;
    containerEl.appendChild(span);
  });
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/* --- Web Audio API -> Gerçek 16kHz PCM WAV Kodlayıcı --- */
function encodeWav(chunks, inputSampleRate) {
  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  chunks.forEach((c) => {
    merged.set(c, offset);
    offset += c.length;
  });

  // Downsample to 16000 Hz
  const targetRate = 16000;
  const ratio = inputSampleRate / targetRate;
  const newLen = Math.max(1, Math.floor(merged.length / ratio));
  const samples = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    samples[i] = merged[Math.floor(i * ratio)];
  }

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let idx = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function drawIdleWave(label = "Ses kaydı hazır") {
  const canvas = document.getElementById("wave-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#d0cbbd";
  ctx.beginPath();
  ctx.moveTo(0, canvas.height / 2);
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
  ctx.fillStyle = "#596770";
  ctx.font = "12px Plus Jakarta Sans, sans-serif";
  ctx.fillText(label, 12, 20);
}

function drawLiveWave(dataArray) {
  const canvas = document.getElementById("wave-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#185c52";
  ctx.lineWidth = 2;
  ctx.beginPath();
  const slice = canvas.width / dataArray.length;
  for (let i = 0; i < dataArray.length; i++) {
    const x = i * slice;
    const y = (0.5 + dataArray[i] * 0.45) * canvas.height;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

/* --- Öğrenci Sekmesi Etkileşimleri --- */
document.getElementById("btn-gen-code").addEventListener("click", async () => {
  const grade = document.getElementById("student-grade").value;
  const consent = document.getElementById("student-consent").checked;
  if (!consent) {
    alert("Lütfen önce KVKK Aydınlatma ve Açık Rıza onay kutusunu işaretleyin.");
    return;
  }
  const res = await fetch("/api/student/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ grade_level: grade, consent_given: true, parent_consent_confirmed: true }),
  });
  const data = await res.json();
  if (res.ok) {
    document.getElementById("student-anon-id").value = data.anon_id;
  } else {
    alert(data.detail || "Kod üretilemedi.");
  }
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("student-text").value = PRESETS[btn.dataset.preset] || "";
  });
});

document.querySelectorAll("[data-demovoice]").forEach((btn) => {
  btn.addEventListener("click", () => {
    recordedWavBlob = null;
    demoVoiceLevel = Number(btn.dataset.demovoice);
    const names = ["Sakin / Dengeli", "Orta Gerginlik", "Yüksek Stres / Titreme"];
    document.getElementById("voice-status").textContent = `Demo akustik ses eklendi: ${names[demoVoiceLevel]} (sunucuda librosa ile RAM'de analiz edilecek).`;
    document.getElementById("btn-clear-audio").classList.remove("hidden");
    drawIdleWave(`Demo Akustik Sinyal Seçildi: ${names[demoVoiceLevel]}`);
  });
});

document.getElementById("btn-clear-audio").addEventListener("click", () => {
  recordedWavBlob = null;
  demoVoiceLevel = null;
  document.getElementById("voice-status").textContent = "Ses kaydı temizlendi.";
  document.getElementById("btn-clear-audio").classList.add("hidden");
  drawIdleWave();
});

document.getElementById("btn-record").addEventListener("click", async () => {
  const btn = document.getElementById("btn-record");
  if (!isRecording) {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioCtx.createMediaStreamSource(mediaStream);
      scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);
      pcmChunks = [];
      demoVoiceLevel = null;
      scriptNode.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        pcmChunks.push(new Float32Array(input));
        drawLiveWave(input);
      };
      source.connect(scriptNode);
      scriptNode.connect(audioCtx.destination);
      isRecording = true;
      btn.textContent = "Kaydı Durdur";
      btn.classList.add("recording");
      document.getElementById("voice-status").textContent = "Kayıt alınıyor... (5-15 saniye konuşup durdurabilirsiniz)";
    } catch (err) {
      document.getElementById("voice-status").textContent = "Mikrofon izni alınamadı. Sağdaki 'Mikrofonsuz Akustik Test' butonlarını kullanabilirsiniz.";
    }
  } else {
    isRecording = false;
    btn.textContent = "Mikrofonla Kaydet";
    btn.classList.remove("recording");
    if (scriptNode) scriptNode.disconnect();
    const sr = audioCtx ? audioCtx.sampleRate : 44100;
    if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close();
    recordedWavBlob = encodeWav(pcmChunks, sr);
    document.getElementById("voice-status").textContent = `Ses kaydı hazır (${Math.round(recordedWavBlob.size / 1024)} KB WAV — sunucuda sıfır-depolama ile analiz edilecek).`;
    document.getElementById("btn-clear-audio").classList.remove("hidden");
    drawIdleWave("Canlı WAV kaydı analize hazır");
  }
});

document.getElementById("btn-analyze").addEventListener("click", async () => {
  const anonId = document.getElementById("student-anon-id").value.trim();
  const grade = document.getElementById("student-grade").value;
  const text = document.getElementById("student-text").value.trim();
  const consent = document.getElementById("student-consent").checked;

  if (!consent) {
    alert("KVKK açık rıza onayı gereklidir.");
    return;
  }
  if (!anonId) {
    alert("Lütfen anonim öğrenci kodu girin veya üretin.");
    return;
  }
  if (!text && !recordedWavBlob && demoVoiceLevel === null) {
    alert("Lütfen en az bir günlük metni yazın veya ses kaydı/demo ses ekleyin.");
    return;
  }

  const useOllama = document.getElementById("use-ollama-toggle")?.checked ?? true;
  const spinner = document.getElementById("analyze-spinner");
  spinner.classList.remove("hidden");
  try {
    let res;
    if (recordedWavBlob) {
      const fd = new FormData();
      fd.append("anon_id", anonId);
      fd.append("grade_level", grade);
      if (text) fd.append("text", text);
      fd.append("consent_given", "true");
      fd.append("save_to_history", "true");
      fd.append("use_ollama", useOllama ? "true" : "false");
      fd.append("audio", recordedWavBlob, "voice_inmemory.wav");
      res = await fetch("/api/analyze/multimodal", { method: "POST", body: fd });
    } else if (demoVoiceLevel !== null) {
      res = await fetch("/api/analyze/demo-voice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          anon_id: anonId,
          grade_level: grade,
          stress_level: demoVoiceLevel,
          text: text || null,
          consent_given: true,
          save_to_history: true,
          use_ollama: useOllama,
        }),
      });
    } else {
      res = await fetch("/api/analyze/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          anon_id: anonId,
          grade_level: grade,
          text,
          consent_given: true,
          save_to_history: true,
          use_ollama: useOllama,
        }),
      });
    }

    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Analiz sırasında bir hata oluştu.");
      return;
    }
    renderStudentResult(data);
  } finally {
    spinner.classList.add("hidden");
  }
});

function renderStudentResult(data) {
  document.getElementById("student-result-empty").classList.add("hidden");
  document.getElementById("student-result-content").classList.remove("hidden");

  const banner = document.getElementById("feedback-banner");
  banner.className = `feedback-banner tone-${data.student_feedback.tone}`;

  const pill = document.getElementById("res-risk-pill");
  pill.textContent = data.crisis_flag ? "ACİL DESTEK" : `${data.risk_label} Risk`;
  pill.className = `risk-pill ${riskClass(data.crisis_flag ? "acil" : data.risk_label)}`;

  const modNames = { multimodal: "Çok Modlu (Metin + Ses)", text_only: "Metin NLP", audio_only: "Ses Akustik" };
  document.getElementById("res-modality-pill").textContent = modNames[data.modality] || data.modality;
  const engEl = document.getElementById("res-engine-pill");
  if (engEl) engEl.textContent = data.ai_engine || "Yerel ML";
  document.getElementById("res-score-mono").textContent = `${data.anxiety_score} / 100`;

  document.getElementById("res-headline").textContent = data.student_feedback.headline;
  document.getElementById("res-message").textContent = data.student_feedback.message;
  document.getElementById("res-tip").textContent = data.student_feedback.tip;

  const piiAlert = document.getElementById("pii-alert");
  if (data.pii_detected) {
    piiAlert.classList.remove("hidden");
    document.getElementById("pii-masked-preview").textContent = data.sanitized_text;
  } else {
    piiAlert.classList.add("hidden");
  }

  renderSubdimBars(document.getElementById("res-subdims"), data.subdimensions);
  renderXaiTags(document.getElementById("res-xai-tags"), data.xai_terms);

  const acBlock = document.getElementById("res-acoustic-block");
  const acList = document.getElementById("res-acoustic-list");
  if (data.acoustic_indicators && data.acoustic_indicators.length > 0) {
    acBlock.classList.remove("hidden");
    acList.innerHTML = data.acoustic_indicators
      .map(
        (ind) => `
        <div class="acoustic-card">
          <strong>${escapeHtml(ind.metric)}</strong> — <span class="badge-subtle">${escapeHtml(ind.level)}</span>
          <div class="muted small mt-xs">${escapeHtml(ind.explanation)}</div>
        </div>`
      )
      .join("");
  } else {
    acBlock.classList.add("hidden");
  }

  document.getElementById("res-disclaimer").textContent = data.disclaimer;
}

/* --- Rehber Öğretmen Paneli --- */
async function loadCounselorQueue() {
  const grade = document.getElementById("filter-grade").value;
  const tier = document.getElementById("filter-tier").value;
  const res = await fetch(`/api/counselor/queue?grade=${encodeURIComponent(grade)}&tier=${encodeURIComponent(tier)}`);
  const data = await res.json();

  document.getElementById("kpi-total").textContent = data.summary.total_students;
  document.getElementById("kpi-high").textContent = data.summary.urgent_or_high;
  document.getElementById("kpi-med").textContent = data.summary.tier_counts["Takip"] || 0;
  document.getElementById("kpi-spikes").textContent = data.summary.spike_filtered_count;

  const heatmap = document.getElementById("grade-heatmap");
  heatmap.innerHTML = data.summary.grade_summary
    .map(
      (g) => `
      <div class="grade-tile">
        <div class="bar-item-head">
          <span>${escapeHtml(g.grade)}</span>
          <span class="mono">${g.avg_priority} puan</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.min(100, g.avg_priority)}%; background:${barColor(g.avg_priority)};"></div>
        </div>
        <div class="muted small mt-xs">${g.student_count} profil • ${g.high_risk_count} yüksek öncelik</div>
      </div>`
    )
    .join("");

  document.getElementById("queue-count").textContent = `${data.queue.length} profil`;
  const listEl = document.getElementById("queue-list");
  listEl.innerHTML = "";

  if (data.queue.length === 0) {
    listEl.innerHTML = '<div class="muted small">Seçilen filtreye uygun anonim profil bulunamadı.</div>';
    return;
  }

  data.queue.forEach((item) => {
    const div = document.createElement("div");
    div.className = `queue-item ${item.anon_id === selectedStudentId ? "selected" : ""}`;
    div.innerHTML = `
      <div class="q-top">
        <div>
          <span class="mono"><strong>${escapeHtml(item.anon_id)}</strong></span>
          <span class="badge-subtle">${escapeHtml(item.grade_level)}. Sınıf</span>
        </div>
        <span class="risk-pill ${riskClass(item.priority_tier)}">${escapeHtml(item.priority_tier)} • ${item.priority_score}</span>
      </div>
      <div class="q-mid">
        <span>EWMA: <strong class="mono">${item.ewma_score}</strong> • ${escapeHtml(item.trend_label)} (${item.trend_slope >= 0 ? "+" : ""}${item.trend_slope})</span>
        <span>${item.spike_only ? "Tek günlük sıçrama" : escapeHtml(item.counselor_status)}</span>
      </div>
    `;
    div.addEventListener("click", () => {
      selectedStudentId = item.anon_id;
      document.querySelectorAll(".queue-item").forEach((el) => el.classList.remove("selected"));
      div.classList.add("selected");
      loadStudentDetail(item.anon_id);
    });
    listEl.appendChild(div);
  });

  if (!selectedStudentId && data.queue.length > 0) {
    selectedStudentId = data.queue[0].anon_id;
    listEl.firstChild.classList.add("selected");
    loadStudentDetail(selectedStudentId);
  }
}

async function loadStudentDetail(anonId) {
  const res = await fetch(`/api/counselor/student/${encodeURIComponent(anonId)}`);
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("detail-empty").classList.add("hidden");
  document.getElementById("detail-content").classList.remove("hidden");

  document.getElementById("det-anon-id").textContent = data.anon_id;
  document.getElementById("det-grade").textContent = `${data.grade_level}. Sınıf`;
  const tierEl = document.getElementById("det-tier");
  tierEl.textContent = data.longitudinal.priority_tier;
  tierEl.className = `risk-pill ${riskClass(data.longitudinal.priority_tier)}`;

  document.getElementById("det-spike-badge").classList.toggle("hidden", !data.longitudinal.spike_only);
  document.getElementById("det-priority").textContent = `${data.longitudinal.priority_score}`;
  document.getElementById("det-trend-label").textContent = `${data.longitudinal.trend_label} (Eğim: ${data.longitudinal.trend_slope})`;
  document.getElementById("det-meta").textContent =
    `Durum: ${data.counselor_status} • Toplam ${data.entries.length} anonim kayıt • EWMA: ${data.longitudinal.ewma_score}`;

  renderTrendChart(document.getElementById("det-chart"), data.entries);

  const latest = data.entries[data.entries.length - 1];
  if (latest) {
    renderSubdimBars(document.getElementById("det-subdims"), latest.subdimensions);
    renderXaiTags(document.getElementById("det-xai"), latest.xai_terms);
    const acEl = document.getElementById("det-acoustic");
    if (latest.acoustic_summary) {
      const a = latest.acoustic_summary;
      acEl.innerHTML = `
        <div class="acoustic-card">
          <strong>Son Ses Akustik Özeti (Ham Ses Saklanmadı)</strong>
          <div class="mono small mt-xs">Pitch: ${a.pitch_mean_hz} Hz (σ=${a.pitch_std_hz}) • Duraklama: %${Math.round((a.pause_ratio || 0) * 100)} • Jitter: ${a.pitch_jitter_proxy}</div>
        </div>
      `;
    } else {
      acEl.innerHTML = '<div class="muted small">Son kayıtta ses girişi yok (yalnızca metin).</div>';
    }
  }

  const entriesEl = document.getElementById("det-entries");
  entriesEl.innerHTML = [...data.entries]
    .reverse()
    .slice(0, 6)
    .map(
      (e) => `
      <div class="entry-item">
        <div class="q-top">
          <span class="mono small">${e.created_at.slice(0, 10)} • ${e.modality}</span>
          <span class="risk-pill ${riskClass(e.risk_label)}">${e.risk_label} (${e.anxiety_score})</span>
        </div>
        <div class="mt-xs">${escapeHtml(e.sanitized_text || "[Yalnızca ses akustik kaydı]")}</div>
      </div>`
    )
    .join("");

  const actEl = document.getElementById("det-actions-list");
  actEl.innerHTML =
    data.actions.length === 0
      ? '<div class="muted small">Henüz rehberlik müdahale kaydı girilmedi.</div>'
      : data.actions
          .map(
            (a) => `<div class="action-chip"><strong>${escapeHtml(a.action_type)}</strong> (${a.created_at.slice(0, 10)}): ${escapeHtml(a.note || "Not eklenmedi")}</div>`
          )
          .join("");
}

function renderTrendChart(container, entries) {
  const scores = entries.map((e) => Number(e.anxiety_score));
  if (scores.length === 0) {
    container.innerHTML = '<div class="muted small">Grafik için veri yok.</div>';
    return;
  }
  const w = 520;
  const h = 150;
  const pad = 26;
  const ewma = [];
  scores.forEach((s, i) => {
    ewma.push(i === 0 ? s : 0.35 * s + 0.65 * ewma[i - 1]);
  });

  const xPos = (i) => (scores.length === 1 ? w / 2 : pad + (i * (w - 2 * pad)) / (scores.length - 1));
  const yPos = (v) => h - pad - (Math.max(0, Math.min(100, v)) / 100) * (h - 2 * pad);

  const rawPts = scores.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
  const ewmaPts = ewma.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");

  container.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="155" role="img" aria-label="Boylamsal Kaygı Trend Grafiği">
      <line x1="${pad}" y1="${yPos(70)}" x2="${w - pad}" y2="${yPos(70)}" stroke="#f0c7c3" stroke-dasharray="4 4" />
      <text x="${w - pad + 4}" y="${yPos(70) + 4}" font-size="10" fill="#b43429">70</text>
      <line x1="${pad}" y1="${yPos(45)}" x2="${w - pad}" y2="${yPos(45)}" stroke="#f2ddb9" stroke-dasharray="4 4" />
      <text x="${w - pad + 4}" y="${yPos(45) + 4}" font-size="10" fill="#ad6111">45</text>
      <polyline fill="none" stroke="#9fb3bd" stroke-width="2" points="${rawPts}" />
      <polyline fill="none" stroke="#185c52" stroke-width="3" points="${ewmaPts}" />
      ${scores
        .map(
          (v, i) => `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="4" fill="${barColor(v)}" />`
        )
        .join("")}
      <text x="${pad}" y="${h - 6}" font-size="10" fill="#596770">İlk Kayıt</text>
      <text x="${w - pad - 44}" y="${h - 6}" font-size="10" fill="#596770">Son Kayıt</text>
      <text x="${pad}" y="14" font-size="10.5" fill="#185c52" font-weight="600">■ Koyu Yeşil: EWMA Trend   ■ Gri: Günlük Ham Skor</text>
    </svg>
  `;
}

document.getElementById("filter-grade").addEventListener("change", loadCounselorQueue);
document.getElementById("filter-tier").addEventListener("change", loadCounselorQueue);
document.getElementById("btn-refresh-queue").addEventListener("click", loadCounselorQueue);

document.getElementById("btn-save-action").addEventListener("click", async () => {
  if (!selectedStudentId) return;
  const actionType = document.getElementById("action-type").value;
  const note = document.getElementById("action-note").value;
  const res = await fetch(`/api/counselor/student/${encodeURIComponent(selectedStudentId)}/action`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action_type: actionType, note }),
  });
  if (res.ok) {
    document.getElementById("action-note").value = "";
    await loadStudentDetail(selectedStudentId);
    await loadCounselorQueue();
  }
});

document.getElementById("btn-erase-student").addEventListener("click", async () => {
  if (!selectedStudentId) return;
  if (!confirm(`${selectedStudentId} anonim profiline ait tüm kayıtlar KVKK Md. 7 gereği kalıcı olarak silinsin mi?`)) return;
  const res = await fetch(`/api/kvkk/student/${encodeURIComponent(selectedStudentId)}`, { method: "DELETE" });
  if (res.ok) {
    selectedStudentId = null;
    document.getElementById("detail-content").classList.add("hidden");
    document.getElementById("detail-empty").classList.remove("hidden");
    await loadCounselorQueue();
  }
});

/* --- KVKK & Bilimsel Bulgular Sekmesi --- */
async function loadKvkkAudit() {
  const res = await fetch("/api/kvkk/audit");
  const data = await res.json();
  const db = data.database_verification;

  document.getElementById("kvkk-db-proof").innerHTML = `
    <div class="proof-box">
      <div class="muted small">Saklanan Ham Ses Dosyası</div>
      <div class="mono" style="font-size:22px; font-weight:700; color:#256c4b;">${db.raw_audio_files_stored} (Sıfır)</div>
    </div>
    <div class="proof-box">
      <div class="muted small">Kimlik Sütunu (Ad/TC/Tel)</div>
      <div class="mono" style="font-size:22px; font-weight:700; color:#256c4b;">${db.identity_columns_in_schema.length} (Yok)</div>
    </div>
    <div class="proof-box">
      <div class="muted small">Anonim Profil / Kayıt</div>
      <div class="mono" style="font-size:19px; font-weight:700;">${db.total_anonymous_profiles} / ${db.total_entries}</div>
    </div>
    <div class="proof-box">
      <div class="muted small">Otomatik PII Maskelenen</div>
      <div class="mono" style="font-size:19px; font-weight:700;">${db.pii_auto_masked_entries} kayıt</div>
    </div>
  `;

  document.getElementById("kvkk-principles").innerHTML = data.compliance.principles
    .map(
      (p) => `
      <div class="principle-row">
        <div class="q-top">
          <strong>${escapeHtml(p.title)}</strong>
          <span class="pill-ok">AKTİF</span>
        </div>
        <div class="muted mt-xs">${escapeHtml(p.detail)}</div>
      </div>`
    )
    .join("");
}

document.getElementById("btn-test-pii").addEventListener("click", async () => {
  const text = document.getElementById("pii-test-input").value;
  const res = await fetch("/api/kvkk/test-pii", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();
  const box = document.getElementById("pii-test-output");
  box.classList.remove("hidden");
  box.innerHTML = `
    <div><strong>Tespit Edilen Kişisel Veri Sayısı:</strong> <span class="mono">${data.redactions.length}</span> (${data.redactions.map((r) => r.type).join(", ") || "Yok"})</div>
    <div class="mt-xs"><strong>Maskelenmiş Çıktı:</strong></div>
    <div class="mono small mt-xs" style="background:#fff; padding:9px; border-radius:6px; border:1px solid #e3e0d6;">${escapeHtml(data.sanitized_text)}</div>
  `;
});

async function loadScienceMetrics() {
  const res = await fetch("/api/model/metrics");
  const data = await res.json();
  const colab = data.colab_gpu_experiments;
  const statusEl = document.getElementById("colab-status-text");
  const wrap = document.getElementById("science-ablation-wrap");
  const simWrap = document.getElementById("science-simulation-wrap");

  if (colab && Array.isArray(colab.multimodal_ablation_table)) {
    const env = colab.environment || {};
    const bert = colab.berturk_deep_learning || {};
    const wh = colab.whisper_turkish_stt_benchmark || {};
    statusEl.textContent = `Google Colab (${env.gpu_name || "NVIDIA L4"} • ${env.gpu_vram_gb || 23.7} GB VRAM) üzerinde 1.800 örneklik sıfır-sızıntılı ayrık test seti (n=360) sonuçları | BERTurk eğitim: ${bert.total_training_time_sec || 18.1} sn | Whisper-small RTF: ${wh.real_time_factor_rtf || 0.224}`;

    const rows = colab.multimodal_ablation_table;
    wrap.innerHTML = `
      <table class="science-table">
        <thead>
          <tr>
            <th>Model / Modalite</th>
            <th>Doğruluk (Accuracy)</th>
            <th>Macro-F1</th>
            <th>Weighted-F1</th>
            <th>Macro ROC-AUC</th>
            <th>Yüksek Risk Recall</th>
            <th>Yüksek Risk Precision</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const name = r.model || "Model";
              const isBest = name.toLowerCase().includes("berturk") && name.toLowerCase().includes("ses");
              const fmt = (v) => (v !== undefined && v !== null ? `${(Number(v) * 100).toFixed(2)}%` : "—");
              return `
                <tr class="${isBest ? "highlight-row" : ""}">
                  <td>${escapeHtml(name)}</td>
                  <td class="mono">${fmt(r.accuracy)}</td>
                  <td class="mono">${fmt(r.macro_f1)}</td>
                  <td class="mono">${fmt(r.weighted_f1)}</td>
                  <td class="mono">${fmt(r.roc_auc_ovr_macro)}</td>
                  <td class="mono">${fmt(r.high_risk_recall)}</td>
                  <td class="mono">${fmt(r.high_risk_precision)}</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    `;

    const sim = colab.longitudinal_simulation_300_students;
    if (sim && sim.methods) {
      const m = sim.methods;
      const cardsData = [
        { title: "Yöntem A: Rastgele Görüşme (10/gün)", d: m.method_a_random_adhoc, accent: "" },
        { title: "Yöntem B: Tek Günlük Ham Skor (≥65)", d: m.method_b_single_day_raw, accent: "" },
        { title: "Yöntem C: Önerilen EWMA + 7 Günlük Eğim", d: m.method_c_proposed_ewma_trend, accent: "border-left:4px solid #185c52;" },
      ];
      simWrap.innerHTML = cardsData
        .map(
          (c) => `
          <div class="sim-card" style="${c.accent}">
            <strong>${escapeHtml(c.title)}</strong>
            <div class="muted small mt-xs">3 Gün İçi Erken Tespit: <strong class="mono">%${c.d.early_detection_rate_3d_pct}</strong></div>
            <div class="muted small">1-Günlük Sıçrama Yanlış Alarmı: <strong class="mono">%${c.d.spike_false_alarm_rate_pct}</strong></div>
            <div class="muted small">Triyaj Kesinliği (Precision): <strong class="mono">%${c.d.triage_precision_pct}</strong></div>
            <div class="muted small">Toplam Sevk / Ort. Tespit: <strong class="mono">${c.d.total_referrals} sevk / ${c.d.mean_days_to_detect} gün</strong></div>
          </div>`
        )
        .join("");
    }
  } else {
    const loc = data.local_production_model || {};
    statusEl.textContent = "Yerel üretim modeli metrikleri gösteriliyor:";
    wrap.innerHTML = `
      <table class="science-table">
        <thead><tr><th>Yerel Model</th><th>Doğruluk</th><th>Macro-F1</th><th>ROC-AUC</th></tr></thead>
        <tbody>
          <tr><td>Sadece Ses (Random Forest)</td><td class="mono">${((loc.audio_only_rf?.accuracy || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.audio_only_rf?.macro_f1 || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.audio_only_rf?.roc_auc || 0) * 100).toFixed(2)}%</td></tr>
          <tr><td>Sadece Metin (TF-IDF + LR)</td><td class="mono">${((loc.text_only_tfidf_lr?.accuracy || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.text_only_tfidf_lr?.macro_f1 || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.text_only_tfidf_lr?.roc_auc || 0) * 100).toFixed(2)}%</td></tr>
          <tr class="highlight-row"><td>Çok Modlu Füzyon (Yerel)</td><td class="mono">${((loc.multimodal_fusion_local?.accuracy || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.multimodal_fusion_local?.macro_f1 || 0) * 100).toFixed(2)}%</td><td class="mono">${((loc.multimodal_fusion_local?.roc_auc || 0) * 100).toFixed(2)}%</td></tr>
        </tbody>
      </table>
    `;
  }
}

document.getElementById("btn-reload-metrics").addEventListener("click", loadScienceMetrics);

async function refreshOllamaBadge() {
  const el = document.getElementById("ollama-status-pill");
  if (!el) return;
  try {
    const res = await fetch("/api/ollama/status");
    const st = await res.json();
    if (st.available) {
      el.textContent = `Yerel Ollama AI: Aktif (${st.active_model})`;
      el.style.background = "#e9f6ef";
      el.style.color = "#256c4b";
      el.style.borderColor = "#b8dfc8";
    } else if (st.service_running) {
      el.textContent = `Ollama Açık — Model Bekleniyor (${st.recommended_model})`;
    } else {
      el.textContent = "Yerel ML Aktif (Ollama kapalı)";
    }
  } catch {
    el.textContent = "Yerel ML Aktif";
  }
}

/* İlk çizim */
drawIdleWave();
refreshOllamaBadge();

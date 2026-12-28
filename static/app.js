const $ = (id) => document.getElementById(id);

async function refreshDocs() {
  const docs = await (await fetch("/api/documents")).json();
  $("docList").innerHTML = docs.map((d) => `
    <li><strong>${escapeHtml(d.name)}</strong> — ${d.pages} page(s), ${d.chunks} chunks
      <button class="deleteBtn" data-id="${d.id}">remove</button></li>`).join("");
  document.querySelectorAll(".deleteBtn").forEach((btn) =>
    btn.addEventListener("click", async () => {
      await fetch(`/api/documents/${btn.dataset.id}`, { method: "DELETE" });
      refreshDocs();
    }));
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

$("uploadBtn").addEventListener("click", async () => {
  const file = $("file").files[0];
  const status = $("uploadStatus");
  if (!file) { status.textContent = "Choose a file first."; status.className = "status error"; return; }
  $("uploadBtn").disabled = true;
  status.className = "status"; status.textContent = "Uploading and indexing…";
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/documents", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed.");
    status.textContent = `Indexed ${data.name}: ${data.pages} page(s), ${data.chunks} chunks.`;
    refreshDocs();
  } catch (err) {
    status.textContent = err.message; status.className = "status error";
  } finally { $("uploadBtn").disabled = false; }
});

async function ask() {
  const question = $("question").value.trim();
  const status = $("askStatus");
  if (question.length < 3) { status.textContent = "Type a question first."; status.className = "status error"; return; }
  $("askBtn").disabled = true;
  status.className = "status"; status.textContent = "Searching the document…";
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Something went wrong.");
    status.textContent = "";
    $("answerBox").hidden = false;
    $("answer").textContent = data.answer;
    $("answerSource").textContent = data.answer_source === "llm" ? "LLM" : "extractive";
    $("sources").innerHTML = data.sources.map((s) => `
      <li><strong>${escapeHtml(s.document)}</strong>, page ${s.page}
        (score ${s.score})<span class="snippet">${escapeHtml(s.snippet)}…</span></li>`).join("");
  } catch (err) {
    status.textContent = err.message; status.className = "status error";
  } finally { $("askBtn").disabled = false; }
}

$("askBtn").addEventListener("click", ask);
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });
refreshDocs();

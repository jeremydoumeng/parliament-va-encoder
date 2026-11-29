/* Shared code of the static site: page chrome, small formatting helpers, platform loading. */
const PAGES = [["index.html", "Analyze"], ["demo.html", "A tool for democracy"], ["method.html", "Method and biases"]];
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const STATE = {index: null};

async function loadData() {
  STATE.index = await fetch("data/index.json").then(r => r.json());
}
async function loadPlatform() {
  await loadData();
  const pf = STATE.index.platform;
  await ENGINE.load(pf.model, pf.reference);
  return pf;
}
/* Header with navigation. */
function chrome(active) {
  document.getElementById("top").innerHTML = `<div class="nav-in">
      <a class="brand" href="index.html">Debate Heat</a>
      <nav aria-label="Pages">${PAGES.map(([h, t]) => `<a href="${h}"${h === active ? ' aria-current="page"' : ""}>${t}</a>`).join("")}</nav>
    </div>`;
}

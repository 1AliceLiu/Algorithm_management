const viewer = document.getElementById("viewer");
const preview = viewer.querySelector("img");
document.addEventListener("click", event => {
  const button = event.target.closest("button.zoom");
  if (!button) return;
  const image = button.querySelector("img");
  preview.alt = image.alt;
  preview.src = image.src;
  preview.style.width = image.naturalHeight
    ? `min(94vw, ${92 * image.naturalWidth / image.naturalHeight}dvh)` : "";
  viewer.showModal();
});
viewer.addEventListener("click", event => {
  if (event.target !== preview) viewer.close();
});

const picker = document.querySelector(".compare .picker");
if (picker) {
  async function showLevels() {
    const base = picker.querySelector('[name="base"]:checked');
    if (!base) return;
    const labels = picker.querySelectorAll("[data-level]");
    for (const label of labels) label.textContent = "";
    for (const box of picker.querySelectorAll('[name="candidate"]')) {
      box.disabled = box.value === base.value;
      if (box.disabled) box.checked = false;
    }
    try {
      const response = await fetch("?levels=" + base.value);
      if (!response.ok) throw new Error();
      const levels = await response.json();
      if (!base.checked) return;
      for (const label of labels) label.textContent = levels[label.dataset.level] || "实验已变化，请刷新";
    } catch {
      if (base.checked) base.closest("tr").querySelector("[data-level]").textContent = "等级查询失败，请刷新";
    }
  }
  picker.addEventListener("change", event => {
    if (event.target.name === "base") showLevels();
  });
  showLevels();
}

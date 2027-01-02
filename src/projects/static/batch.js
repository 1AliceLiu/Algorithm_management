const notice = document.querySelector("#draft-notice");
function showNotice(message, onConfirm) {
  notice.querySelector("p").textContent = message;
  const confirm = notice.querySelector(".danger");
  confirm.hidden = !onConfirm;
  confirm.onclick = onConfirm ? () => { notice.close(); onConfirm(); } : null;
  notice.showModal();
}

function bindDraft(form) {
  const discard = form.dataset.discard;
  if (discard) {
    form.querySelector("button").onclick = () => showNotice(
      "取消草稿「" + discard + "」？已导入批次和检查报告将保留。", () => form.requestSubmit()
    );
  }
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const button = event.submitter;
    const url = button?.hasAttribute("formaction") ? button.formAction : form.action;
    const data = new FormData(form);
    const buttons = form.querySelectorAll("button");
    buttons.forEach(b => b.disabled = true);
    try {
      const response = await fetch(url, {method: "POST", body: data});
      if (response.ok && response.redirected) {
        if (discard) location.reload();
        else location.assign(response.url);
        return;
      }
      if (response.ok && form.hasAttribute("data-split")) {
        const page = new DOMParser().parseFromString(await response.text(), "text/html");
        const main = page.querySelector("main");
        bindDraft(main.querySelector("form[data-split]"));
        document.querySelector("main").replaceWith(main);
        window.scrollTo(0, 0);
        return;
      }
      if (response.status === 403 && response.headers.get("content-type")?.includes("text/html")) {
        showNotice("页面已失效，请刷新后重试");
        return;
      }
      const {detail} = await response.json();
      showNotice(typeof detail === "string" ? detail : "请选择批次并核对草稿名称");
    } catch {
      showNotice("未收到操作结果，请刷新页面核对");
    } finally {
      buttons.forEach(b => b.disabled = false);
    }
  });
}
document.querySelectorAll("form[data-draft],form[data-split]").forEach(bindDraft);

for (const form of document.querySelectorAll("form[data-directory]")) {
  form.addEventListener("submit", event => {
    const button = event.submitter;
    if (!button) return;
    const title = button.textContent;
    button.textContent = "校验中…";
    window.addEventListener("pageshow", () => { button.textContent = title; }, {once: true});
  });
}

const confirmBatch = document.querySelector("#confirm-batch[data-total]");
if (confirmBatch && window.TextDecoderStream) {
  confirmBatch.addEventListener("submit", async event => {
    event.preventDefault();
    const button = confirmBatch.querySelector("button");
    const status = document.querySelector("#import-status");
    const progress = status.querySelector("progress");
    const label = status.querySelector("span");
    button.disabled = true;
    status.hidden = false;
    progress.value = 0;
    label.textContent = "正在校验";
    try {
      const response = await fetch(confirmBatch.action, {
        method: "POST", body: new FormData(confirmBatch),
        headers: {Accept: "application/x-ndjson"}
      });
      if (!response.ok) throw new Error();
      let pending = "";
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      while (true) {
        const {value, done} = await reader.read();
        if (done) throw new Error();
        const lines = (pending + value).split("\n");
        pending = lines.pop();
        for (const line of lines) {
          const result = JSON.parse(line);
          if (result.location) {
            location.replace(result.location);
            return;
          }
          if (result.error) {
            label.textContent = result.error;
            button.disabled = false;
            return;
          }
          progress.value = result.processed;
          label.textContent = result.processed === progress.max
            ? "正在提交" : `已处理 ${result.processed} / ${progress.max}`;
        }
      }
    } catch {
      label.textContent = "未收到导入结果，请返回批次列表核对";
      button.disabled = false;
    }
  });
}

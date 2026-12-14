const number = new Intl.NumberFormat("tr-TR");
const score = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 6, maximumFractionDigits: 8 });

function writeFields(container, fields) {
  for (const [name, text] of Object.entries(fields)) {
    container.querySelector(`[data-field="${name}"]`).textContent = text;
  }
}

function deviceFields(row) {
  return {
    status: row.attack === null ? "Beklemede" : row.attack ? "Saldırı altında" : "Sağlıklı",
    ip: row.ip,
    score: row.score === null ? "—" : score.format(row.score),
    record: row.record === null ? "—" : number.format(row.record),
  };
}

export default function renderConsole({ parentElement, data }) {
  const root = parentElement.querySelector(".sg-live");
  const rows = new Map(data.frame.map(row => [row.device, row]));
  const nodes = [...root.querySelectorAll(".sg-node")];
  const alarms = data.frame.filter(row => row.attack);
  const detail = root.querySelector(".sg-device-detail");
  const detailEmpty = detail.querySelector(".sg-detail-empty");
  const detailContent = detail.querySelector(".sg-detail-content");
  const ready = data.ready;

  writeFields(root, {
    healthyCount: `${number.format(data.frame.length - alarms.length)} sağlıklı`,
    attackCount: `${number.format(alarms.length)} saldırı altında`,
  });
  root.classList.toggle("idle", ready);
  root.classList.toggle("running", data.playing && !ready);
  root.querySelector(".sg-counts").hidden = ready;

  for (const node of nodes) {
    const row = rows.get(node.dataset.device);
    node.classList.toggle("attack", row.attack === true);
    writeFields(node, deviceFields(row));
  }
  for (const link of root.querySelectorAll("[data-link]")) {
    link.classList.toggle("attack", rows.get(link.dataset.link).attack === true);
  }

  const alarmList = root.querySelector(".sg-alarm-list");
  const alarmKey = ready ? "ready" : alarms.map(row => row.device).join(";");
  if (alarmList.dataset.key !== alarmKey) {
    alarmList.dataset.key = alarmKey;
    if (alarms.length === 0) {
      alarmList.textContent = ready ? "Beklemede" : "Aktif alarm yok.";
    } else {
      alarmList.replaceChildren(...alarms.map(row => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "sg-alarm-button";
        button.dataset.device = row.device;
        const name = document.createElement("strong");
        name.textContent = row.name;
        button.append(name);
        return button;
      }));
    }
  }

  const history = root.querySelector(".sg-event-list");
  const historyKey = JSON.stringify(data.events);
  if (history.dataset.key !== historyKey) {
    history.dataset.key = historyKey;
    root.querySelector(".sg-history-empty").hidden = data.events.length > 0;
    history.replaceChildren(...data.events.map(([tick, name, attack]) => {
      const item = document.createElement("li");
      item.classList.toggle("attack", attack);
      const status = document.createElement("span");
      status.textContent = attack ? "Saldırı altında" : "Sağlıklı duruma döndü";
      const device = document.createElement("strong");
      device.textContent = name;
      const turn = document.createElement("span");
      turn.className = "sg-event-turn";
      turn.textContent = `Tur ${number.format(tick)}`;
      item.append(device, status, turn);
      return item;
    }));
  }

  function select(device) {
    const row = rows.get(device);
    if (row) root.dataset.selected = device;
    for (const button of root.querySelectorAll("button[data-device]")) {
      button.setAttribute("aria-pressed", String(button.dataset.device === device));
    }
    detailEmpty.hidden = Boolean(row);
    detail.classList.toggle("attack", row?.attack === true);
    if (row) writeFields(detailContent, { name: row.name, role: row.role, ...deviceFields(row) });
  }

  select(root.dataset.selected);
  root.onclick = event => {
    const button = event.target.closest("button[data-device]");
    if (button && button.dataset.device !== root.dataset.selected) {
      select(button.dataset.device);
    }
  };
}

"""Replay audited traffic through the deployed model in Streamlit."""

from collections import deque
from html import escape
import json
from pathlib import Path
from random import Random

import numpy as np
import streamlit as st

from dashboard.backend import ROOT, score_matrix, sha256


DEVICES = {
    "Danmini_Doorbell": ("Danmini", "Kapı zili", "doorbell", 14, 16),
    "Ecobee_Thermostat": ("Ecobee", "Termostat", "sensor", 50, 16),
    "Ennio_Doorbell": ("Ennio", "Kapı zili", "doorbell", 86, 16),
    "Philips_B120N10_Baby_Monitor": ("Philips B120N10", "Bebek monitörü", "camera", 14, 50),
    "Provision_PT_737E_Security_Camera": ("Provision 737E", "Güvenlik kamerası", "camera", 86, 50),
    "Provision_PT_838_Security_Camera": ("Provision 838", "Güvenlik kamerası", "camera", 14, 84),
    "Samsung_SNH_1011_N_Webcam": ("Samsung SNH", "Web kamerası", "camera", 86, 84),
    "SimpleHome_XCS7_1002_WHT_Security_Camera": ("SimpleHome 1002", "Güvenlik kamerası", "camera", 38, 84),
    "SimpleHome_XCS7_1003_WHT_Security_Camera": ("SimpleHome 1003", "Güvenlik kamerası", "camera", 62, 84),
}
NO_MIRAI = {"Ennio_Doorbell", "Samsung_SNH_1011_N_Webcam"}
FAMILIES = ("Normal", "Gafgyt", "Mirai")
PLAYBACK_SECONDS = 1.5
TRAFFIC = ROOT / "deployment" / "live_traffic.npz"
ASSETS = Path(__file__).parent
DEVICE_ROWS = [
    {"device": device, "name": spec[0], "role": spec[1], "ip": f"192.168.1.{21 + i}"}
    for i, (device, spec) in enumerate(DEVICES.items())
]


@st.cache_resource
def load_traffic(expected_sha, index_sha, input_columns, model_columns):
    if sha256(TRAFFIC) != expected_sha:
        raise ValueError("Trafik oynatma dosyasının SHA-256 değeri doğrulanamadı.")
    with np.load(TRAFFIC, allow_pickle=False) as bundle:
        metadata = json.loads(str(bundle["metadata"]))
        values = bundle["values"]
    groups = metadata["groups"]
    expected = {(device, family) for device in DEVICES for family in FAMILIES
                if family != "Mirai" or device not in NO_MIRAI}
    if (metadata["format_version"] != 1 or metadata["index_sha256"] != index_sha
            or metadata["features"] != list(input_columns) or len(groups) != len(expected)
            or {(row["device"], row["family"]) for row in groups} != expected
            or values.ndim != 3 or values.shape[0] != len(expected) or values.shape[1] == 0
            or values.shape[2] != len(input_columns) or not np.isfinite(values).all()
            or any(len(row["records"]) != values.shape[1] for row in groups)):
        raise ValueError("Trafik oynatma dosyası cihaz listesi veya model şemasıyla eşleşmiyor.")
    values = np.ascontiguousarray(values[:, :, [input_columns.index(name) for name in model_columns]])
    values.setflags(write=False)
    return {(row["device"], row["family"]): (row, matrix)
            for row, matrix in zip(groups, values, strict=True)}


def new_replay():
    rng = Random(42)
    return {
        "tick": 0, "random": rng, "change_at": rng.randint(3, 5), "incident": None,
        "frame": [dict(row, record=None, score=None, attack=None) for row in DEVICE_ROWS],
        "events": deque(maxlen=6),
    }


def advance_replay(state, traffic, incident_sources, model, threshold):
    tick = state["tick"] + 1
    if tick == state["change_at"]:
        rng = state["random"]
        if state["incident"] is None:
            state["incident"] = rng.choice(incident_sources)
            state["change_at"] = tick + rng.randint(2, 4)
        else:
            state["incident"] = None
            state["change_at"] = tick + rng.randint(4, 9)
    incident_device, incident_family = state["incident"] or (None, "Normal")
    inputs, frame = [], []
    for i, identity in enumerate(DEVICE_ROWS):
        device = identity["device"]
        family = incident_family if device == incident_device else "Normal"
        source, rows = traffic[device, family]
        position = (tick - 1 + i) % len(rows)
        inputs.append(rows[position])
        frame.append(dict(identity, record=source["records"][position]))
    scores, labels = score_matrix(np.stack(inputs), model, threshold)
    for row, previous, score, attack in zip(frame, state["frame"], scores, labels, strict=True):
        row.update(score=float(score), attack=bool(attack))
        if row["attack"] != bool(previous["attack"]):
            state["events"].appendleft((tick, row["name"], row["attack"]))
    state.update(tick=tick, frame=frame)


def toggle_simulation():
    st.session_state["simulation_playing"] = not st.session_state.get("simulation_playing", False)


def reset_simulation():
    st.session_state["simulation"] = new_replay()


def node_html(device, delay_index):
    name, role, icon, x, y = DEVICES[device]
    edge = "right" if x > 75 else "left" if x < 25 else "middle"
    vertical = "up" if y > 65 else "down"
    return f"""
      <button type="button" class="sg-node {edge} {vertical}" style="--x:{x}%;--y:{y}%;--packet-order:{delay_index}"
              data-device="{device}" aria-pressed="false"
              aria-labelledby="sg-name-{device} sg-label-{device}" aria-describedby="sg-info-{device}">
        <span class="sg-device-icon {icon}" aria-hidden="true"></span>
        <span id="sg-name-{device}" class="sg-device-name">{escape(name)}</span>
        <span id="sg-label-{device}" class="sg-device-state"><i></i><span data-field="status"></span></span>
        <span id="sg-info-{device}" class="sg-popover" role="tooltip">
          <strong>{escape(name)} <span>{escape(role)}</span></strong>
          <span><b>Demo IP</b><code data-field="ip"></code></span>
          <span><b>Ağ geçidi</b><code>192.168.1.1</code></span>
          <span><b>N‑BaIoT kayıt no.</b><span data-field="record"></span></span>
          <span><b>Zararlı skoru</b><code data-field="score"></code></span>
        </span>
      </button>"""


def console_html():
    links = [
        f'<span class="sg-wire" data-link="{device}" '
        f'style="--link-x:{x - 50};--link-y:{y - 50};--packet-order:{i}"></span>'
        for i, (device, (_, _, _, x, y)) in enumerate(DEVICES.items())
    ]
    nodes = [node_html(device, i) for i, device in enumerate(DEVICES)]
    return f"""
      <section class="sg-live" aria-label="Canlı ağ izleme">
        <div class="sg-console-layout">
          <section class="sg-network-panel" aria-label="Ağ topolojisi">
            <header class="sg-console-heading">
              <h2>Ağ topolojisi</h2>
              <div class="sg-counts" aria-label="Cihaz durumları">
                <span class="sg-count"><i></i><span data-field="healthyCount"></span></span>
                <span class="sg-count sg-alert-count"><i></i><span data-field="attackCount"></span></span>
              </div>
            </header>
            <div class="sg-network" role="group" aria-label="Ağ geçidine bağlı dokuz cihaz">
              <div class="sg-wires" aria-hidden="true">{''.join(links)}</div>
              <div class="sg-gateway"><span class="sg-router" aria-hidden="true"></span>
                <strong>Ağ geçidi</strong><code>192.168.1.1</code></div>
              {''.join(nodes)}
            </div>
          </section>
          <aside class="sg-console-side" aria-label="Cihaz ayrıntıları ve alarmlar">
            <section class="sg-device-detail" aria-labelledby="sg-detail-heading">
              <h2 id="sg-detail-heading">Seçili cihaz</h2>
              <div class="sg-detail-body">
                <p class="sg-detail-empty">Henüz cihaz seçilmedi. Bilgilerini görmek için ağ topolojisindeki bir cihaza tıklayın.</p>
                <div class="sg-detail-content">
                  <h3 data-field="name"></h3>
                  <p class="sg-detail-role" data-field="role"></p>
                  <span class="sg-detail-status"><i></i><span data-field="status"></span></span>
                  <dl>
                    <div><dt>Demo IP</dt><dd><code data-field="ip"></code></dd></div>
                    <div><dt>Zararlı skoru</dt><dd><code data-field="score"></code></dd></div>
                    <div><dt>N‑BaIoT kaydı</dt><dd data-field="record"></dd></div>
                  </dl>
                </div>
              </div>
            </section>
            <section class="sg-active-alarms" aria-label="Aktif alarmlar">
              <h2>Aktif alarmlar</h2>
              <div class="sg-alarm-list" aria-live="polite"></div>
            </section>
            <section class="sg-history" aria-label="Son olaylar">
              <h2>Son olaylar</h2>
              <p class="sg-history-empty">Henüz olay yok.</p>
              <ol class="sg-event-list" tabindex="0" aria-label="Son olayların listesi"></ol>
            </section>
          </aside>
        </div>
      </section>"""


live_console = st.components.v2.component(
    "smartguard_live_console", html=console_html(),
    css=(ASSETS / "live.css").read_text(encoding="utf-8"),
    js=(ASSETS / "live.js").read_text(encoding="utf-8"),
)


def show_live(release, model):
    serving = release["serving"]
    traffic = load_traffic(release["replay"]["sha256"], release["index_sha256"],
                           tuple(release["input_features"]), tuple(serving["features"]))
    incident_sources = tuple(key for key in traffic if key[1] != "Normal")
    identity = (serving["model_sha256"], serving["threshold"])
    if st.session_state.get("model_identity") != identity:
        st.session_state["model_identity"] = identity
        st.session_state["simulation"] = new_replay()
        st.session_state["simulation_playing"] = False
    playing = st.session_state.get("simulation_playing", False)
    if "simulation" not in st.session_state:
        st.session_state["simulation"] = new_replay()
    state = st.session_state["simulation"]
    center = st.container(key="operations_center")
    center.html(ASSETS / "operations.css")
    with center.container(key="operations_header"):
        heading, controls = st.columns((3, 2), vertical_alignment="center", gap="small")
        heading.html('<header class="sg-page-header"><h1>Ağ Merkezi</h1></header>')
        with controls.container(key="operations_controls", horizontal=True, horizontal_alignment="right",
                                vertical_alignment="center", gap="small"):
            play_label = "Duraklat" if playing else "Devam et" if state["tick"] else "Simülasyonu başlat"
            play_icon = ":material/pause:" if playing else ":material/play_arrow:"
            st.button(play_label, key="simulation_toggle", type="primary", icon=play_icon, on_click=toggle_simulation)
            st.button("Baştan al", key="simulation_reset", icon=":material/restart_alt:",
                      disabled=not playing and not state["tick"], on_click=reset_simulation)

    @st.fragment(run_every=PLAYBACK_SECONDS if playing else None)
    def render_frame():
        state = st.session_state["simulation"]
        if playing:
            advance_replay(state, traffic, incident_sources, model, serving["threshold"])
        live_console(key="smartguard_live_operations", data={
            "frame": state["frame"],
            "ready": state["tick"] == 0, "playing": playing, "events": list(state["events"]),
        })

    with center:
        render_frame()

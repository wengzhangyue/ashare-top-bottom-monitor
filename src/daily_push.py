"""
Daily Scheduled Push Runner: AKShare Refresh -> V3 Model -> High-DPI Snapshots -> Feishu + Email.

Features:
- Trading-day guard (skips weekends & China A-share holidays automatically unless --force)
- Same-day deduplication (17:30 primary + 20:30 fallback check sends at most once per trade date)
- State-change alerting (prominent subject & red/green header when any index enters/confirms top/bottom)
- Dual delivery:
    1) Feishu Custom Bot Interactive Card (plus optional native PNG image upload if FEISHU_APP_ID/SECRET set)
    2) SMTP HTML Email with inline embedded CID PNG snapshots + full PNG attachments
- Zero-dependency .env loader (no python-dotenv needed)

Usage:
  python src/daily_push.py --dry-run --no-refresh   # Generate snapshots & preview payloads locally
  python src/daily_push.py --force --no-refresh     # Send real test push using cached data
  python src/daily_push.py                          # Standard scheduled production run
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import hmac
import json
import mimetypes
import os
import smtplib
import subprocess
import sys
import time
import urllib.request
from email.header import Header
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import OUT_DIR, run_full_backtest  # noqa: E402
from collect import DATA_DIR, collect_all  # noqa: E402
from monitor_data import enrich_monitor_payload  # noqa: E402
from render_report import render_dashboard_and_pngs  # noqa: E402
from snapshot import capture_daily_snapshots  # noqa: E402

ENV_FILE = ROOT / ".env"
STATE_FILE = DATA_DIR / "push_state.json"
LOG_DIR = OUT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "daily_push.log"


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_env(path: Path = ENV_FILE) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            env[k] = v
    # Process environment overrides .env if explicitly set
    for k in (
        "FEISHU_WEBHOOK_URL",
        "FEISHU_WEBHOOK_SECRET",
        "FEISHU_APP_ID",
        "FEISHU_APP_SECRET",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USE_SSL",
        "SMTP_USER",
        "SMTP_PASS",
        "EMAIL_TO",
        "EMAIL_FROM_NAME",
        "PUSH_ALWAYS_DAILY",
        "PAGES_URL",
        "AUTO_GIT_PUSH_DATA",
    ):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def load_state() -> Dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: Dict) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_state_changes(payload: Dict, prev_state: Dict) -> List[str]:
    prev_map = prev_state.get("index_states", {})
    changes: List[str] = []
    for idx in payload["indices"]:
        code = idx["code"]
        cur = idx["state_label"]
        old = prev_map.get(code)
        if old is not None and old != cur:
            changes.append(f"{idx['name']}：{old} → {cur}")
    return changes


def build_subject_and_header(payload: Dict, changes: List[str]) -> Tuple[str, str]:
    m = payload["market"]
    act = payload["action_summary"]
    date_str = m["date"]
    regime = m["regime"]

    has_confirm = bool(act["bot_conf_names"] or act["top_conf_names"])
    has_alert = bool(changes or has_confirm)

    if has_confirm:
        prefix = "🚨【顶底确认提醒】"
        color = "green" if act["bot_conf_names"] else "red"
    elif changes:
        prefix = "⚡【顶底状态变更】"
        color = "orange"
    elif act["bot_watch_names"]:
        prefix = "📊【A股顶底日报】"
        color = "turquoise"
    elif act["top_watch_names"]:
        prefix = "⚠️【A股顶底日报】"
        color = "carmine"
    else:
        prefix = "📊【A股顶底日报】"
        color = "blue"

    detail = ""
    if changes:
        detail = " · " + " / ".join(changes[:2])
    elif act["bot_watch_names"]:
        detail = f" (底警戒: {'/'.join(act['bot_watch_names'])})"
    elif act["top_watch_names"]:
        detail = f" (顶警戒: {'/'.join(act['top_watch_names'])})"

    subject = f"{prefix} {date_str} | {regime}{detail}"
    return subject, color


def _fmt_pct(v: Optional[float], d: int = 1, sign: bool = False) -> str:
    if v is None:
        return "—"
    s = f"{v * 100:.{d}f}%"
    return f"+{s}" if (sign and v > 0) else s


def upload_feishu_image(app_id: str, app_secret: str, image_path: Path) -> Optional[str]:
    """Upload PNG image via Feishu Open API to embed directly inside Interactive Card."""
    if not app_id or not app_secret or not image_path.exists():
        return None
    import requests

    # 1. Get tenant_access_token
    tok_resp = requests.post(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        json={"app_id": app_id, "app_secret": app_secret},
        timeout=15,
    )
    tok_data = tok_resp.json()
    token = tok_data.get("tenant_access_token")
    if not token:
        log(f"WARN Feishu token fetch failed: {tok_data}")
        return None

    # 2. Multipart upload to /open-apis/im/v1/images
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
    with image_path.open("rb") as f:
        up_resp = requests.post(
            "https://open.feishu.cn/open-apis/im/v1/images",
            headers={"Authorization": f"Bearer {token}"},
            data={"image_type": "message"},
            files={"image": (image_path.name, f, mime_type)},
            timeout=30,
        )
    try:
        up_data = up_resp.json()
    except Exception:
        log(f"WARN Feishu image upload HTTP {up_resp.status_code}: {up_resp.text[:240]}")
        return None

    img_key = up_data.get("data", {}).get("image_key")
    if not img_key:
        log(f"WARN Feishu image upload failed (HTTP {up_resp.status_code}): code={up_data.get('code')} msg={up_data.get('msg')}")
        return None
    log(f"OK   Feishu image uploaded: {image_path.name} -> {img_key}")
    return img_key


def build_feishu_card(
    payload: Dict,
    changes: List[str],
    subject: str,
    header_color: str,
    image_keys: List[Tuple[str, str]],
    pages_url: str = "https://wengzhangyue.github.io/ashare-top-bottom-monitor/",
) -> Dict:
    m = payload["market"]
    act = payload["action_summary"]

    lines = [
        f"**交易日期**：`{m['date']}`　｜　**多指数结构状态**：**{m['regime']}**",
        f"**第二层晴雨表**：31申万行业MA60宽度 `{_fmt_pct(m['breadth_ma60'])}`（行业250日回撤中位 `{_fmt_pct(m['ind_dd250_med'])}`）｜ 破净率 `{_fmt_pct(m['below_net_ratio'], 2)}`（分位 `{_fmt_pct(m['below_net_pct_750'])}`）｜ 拥挤度分位 `{_fmt_pct(m['congestion_pct_750'])}` ｜ 两融 `{m['margin_bal']:.0f}亿`（60日 `{_fmt_pct(m['margin_roc_60'], 1, True)}`）",
    ]
    if changes:
        lines.append("**⚡ 今日状态变更**：" + "；".join(changes))
    for note in act["notes"]:
        lines.append(f"• {note}")

    idx_lines = ["**七大宽基与风格指数实时状态**"]
    for idx in payload["indices"]:
        icon = "🟢" if idx["state"] > 0 else ("🔴" if idx["state"] < 0 else "⚪")
        extra = ""
        wp = idx.get("watch_progress")
        if wp:
            extra = f" ｜ 确认进度 `{wp['progress_pct']}%` → 目标位 `{wp['target_close']}`"
        idx_lines.append(
            f"{icon} **{idx['name']}** `{idx['close']}` ｜ ERP分位 `{_fmt_pct(idx['erp_pct_blend'], 0)}` ｜ 500日回撤 `{_fmt_pct(idx['dd_500'])}` ｜ 压力(底/顶) `{idx['bot_pressure']:.0f}/{idx['top_pressure']:.0f}` ｜ **{idx['state_label']}**{extra}"
        )

    elements: List[Dict] = [
        {"tag": "markdown", "content": "\n".join(lines)},
        {"tag": "hr"},
        {"tag": "markdown", "content": "\n".join(idx_lines)},
    ]

    for title, img_key in image_keys:
        elements.append({"tag": "hr"})
        elements.append(
            {
                "tag": "img",
                "img_key": img_key,
                "alt": {"tag": "plain_text", "content": title},
                "mode": "fit_horizontal",
                "preview": True,
            }
        )

    if pages_url:
        actions_url = pages_url.rstrip("/")
        repo_actions = "https://github.com/wengzhangyue/ashare-top-bottom-monitor/actions"
        elements.append({"tag": "hr"})
        elements.append(
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "🔗 打开在线交互看板（实时缩放/切换7大指数）"},
                        "type": "primary",
                        "url": pages_url,
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "⚡ Actions 自动更新记录"},
                        "type": "default",
                        "url": repo_actions,
                    },
                ],
            }
        )

    if not image_keys:
        elements.append(
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": "提示：高清监控看板 PNG 快照已同步发送至收件邮箱（如需飞书卡片直嵌图片，可在 .env 中补充 FEISHU_APP_ID/SECRET）。",
                    }
                ],
            }
        )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": subject},
                "template": header_color,
            },
            "elements": elements,
        },
    }


def send_feishu(env: Dict[str, str], card_payload: Dict) -> bool:
    webhook = env.get("FEISHU_WEBHOOK_URL", "").strip()
    if not webhook:
        log("SKIP Feishu push: FEISHU_WEBHOOK_URL is not configured in .env")
        return False

    body = dict(card_payload)
    secret = env.get("FEISHU_WEBHOOK_SECRET", "").strip()
    if secret:
        timestamp = str(int(time.time()))
        string_to_sign = f"{timestamp}\n{secret}"
        hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
        body["timestamp"] = timestamp
        body["sign"] = base64.b64encode(hmac_code).decode("utf-8")

    req = urllib.request.Request(
        webhook,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        res_data = json.loads(resp.read().decode("utf-8"))
    ok = (res_data.get("code", 0) == 0) and (res_data.get("StatusCode", 0) == 0)
    if not ok:
        raise RuntimeError(f"Feishu webhook returned error: {res_data}")
    log("OK   Feishu interactive card delivered.")
    return True


def build_email_html(
    payload: Dict,
    changes: List[str],
    subject: str,
    has_overview: bool,
    pages_url: str = "https://wengzhangyue.github.io/ashare-top-bottom-monitor/",
) -> str:
    m = payload["market"]
    act = payload["action_summary"]

    rows_html = []
    for idx in payload["indices"]:
        st = idx["state"]
        badge_bg = "#065f46" if st > 0 else ("#7f1d1d" if st < 0 else "#334155")
        badge_fg = "#6ee7b7" if st > 0 else ("#fca5a5" if st < 0 else "#e2e8f0")
        wp = idx.get("watch_progress")
        prog_str = (
            f"{wp['progress_pct']}% → 目标 {wp['target_close']} ({_fmt_pct(wp['gap_pct'], 1, True)})"
            if wp
            else "—"
        )
        rows_html.append(
            f"""
            <tr>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;font-weight:700;">{idx['name']} <span style="color:#64748b;font-weight:400;">{idx['code']}</span></td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right;">{idx['close']:.2f}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right;">{_fmt_pct(idx['erp_pct_blend'], 1)}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right;">{_fmt_pct(idx['dd_500'], 1)}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right;">{_fmt_pct(idx['adaptive_thresh'], 2)}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:center;">{idx['bot_pressure']:.0f} / {idx['top_pressure']:.0f}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:center;">
                <span style="display:inline-block;padding:2px 8px;border-radius:12px;background:{badge_bg};color:{badge_fg};font-size:12px;font-weight:700;">{idx['state_label']}</span>
              </td>
              <td style="padding:8px 10px;border-bottom:1px solid #e2e8f0;font-size:12px;color:#334155;">{prog_str}</td>
            </tr>
            """
        )

    changes_block = ""
    if changes:
        changes_block = (
            '<div style="background:#fef3c7;border-left:4px solid #f59e0b;padding:10px 14px;margin:12px 0;border-radius:6px;color:#92400e;font-weight:600;">'
            "⚡ 今日触发状态变更：" + "；".join(changes) + "</div>"
        )

    notes_li = "".join(f"<li style='margin:4px 0;'>{n}</li>" for n in act["notes"])
    overview_img = (
        '<h3 style="margin:22px 0 8px;color:#0f172a;">三、沪深300 V3 顶底区间与净值走势快照</h3>'
        '<img src="cid:snap_overview" alt="沪深300 V3走势快照" style="width:100%;max-width:1100px;border-radius:10px;border:1px solid #cbd5e1;" />'
        if has_overview
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8" /></head>
<body style="margin:0;padding:20px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Microsoft YaHei',sans-serif;color:#0f172a;">
  <div style="max-width:1120px;margin:0 auto;background:#ffffff;border-radius:12px;padding:24px 28px;border:1px solid #e2e8f0;">
    <h2 style="margin:0 0 6px;font-size:20px;color:#0f172a;">{subject}</h2>
    <p style="margin:0 0 14px;font-size:13px;color:#475569;">
      数据截止：<strong>{m['date']}</strong> ｜ 31申万行业MA60宽度：<strong>{_fmt_pct(m['breadth_ma60'])}</strong> ｜
      全A破净率：<strong>{_fmt_pct(m['below_net_ratio'], 2)}</strong>（750日分位 {_fmt_pct(m['below_net_pct_750'])}）｜
      拥挤度分位：<strong>{_fmt_pct(m['congestion_pct_750'])}</strong> ｜ 两融余额：<strong>{m['margin_bal']:.0f}亿</strong>（60日 {_fmt_pct(m['margin_roc_60'], 1, True)}）
    </p>
    {changes_block}
    <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px 16px;margin-bottom:18px;">
      <div style="font-weight:700;margin-bottom:6px;color:#0f172a;">今日操作与结构监控结论</div>
      <ul style="margin:0;padding-left:18px;font-size:13.5px;color:#334155;">{notes_li}</ul>
      <div style="margin-top:12px;">
        <a href="{pages_url}" target="_blank" style="display:inline-block;padding:8px 16px;background:#2563eb;color:#ffffff;text-decoration:none;border-radius:6px;font-size:13px;font-weight:700;">🔗 打开在线交互看板（GitHub Pages）</a>
      </div>
    </div>

    <h3 style="margin:0 0 10px;color:#0f172a;">一、七大指数实时状态与确认进度</h3>
    <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:20px;">
      <thead>
        <tr style="background:#f1f5f9;color:#475569;">
          <th style="padding:8px 10px;text-align:left;border-bottom:2px solid #cbd5e1;">指数</th>
          <th style="padding:8px 10px;text-align:right;border-bottom:2px solid #cbd5e1;">收盘价</th>
          <th style="padding:8px 10px;text-align:right;border-bottom:2px solid #cbd5e1;">ERP分位</th>
          <th style="padding:8px 10px;text-align:right;border-bottom:2px solid #cbd5e1;">500日回撤</th>
          <th style="padding:8px 10px;text-align:right;border-bottom:2px solid #cbd5e1;">ATR阈值</th>
          <th style="padding:8px 10px;text-align:center;border-bottom:2px solid #cbd5e1;">底/顶压力</th>
          <th style="padding:8px 10px;text-align:center;border-bottom:2px solid #cbd5e1;">当前状态</th>
          <th style="padding:8px 10px;text-align:left;border-bottom:2px solid #cbd5e1;">ATR确认进度</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>

    <h3 style="margin:18px 0 8px;color:#0f172a;">二、今日监控总控台与31申万行业热力图快照</h3>
    <img src="cid:snap_console" alt="今日监控总控台快照" style="width:100%;max-width:1100px;border-radius:10px;border:1px solid #cbd5e1;" />

    {overview_img}

    <p style="margin-top:20px;font-size:12px;color:#64748b;border-top:1px solid #e2e8f0;padding-top:12px;">
      由本地 A股多指数顶底监控系统（V3 三层自适应模型 · 零未来函数审计通过）自动生成并推送。高清原图同时附在邮件附件中。
    </p>
  </div>
</body>
</html>"""


def send_email_smtp(
    env: Dict[str, str],
    subject: str,
    html_body: str,
    snapshots: Dict[str, Path],
) -> bool:
    host = env.get("SMTP_HOST", "").strip()
    port = int(env.get("SMTP_PORT", "465") or "465")
    use_ssl = env.get("SMTP_USE_SSL", "true").lower() in ("1", "true", "yes")
    user = env.get("SMTP_USER", "").strip()
    password = env.get("SMTP_PASS", "").strip()
    to_raw = env.get("EMAIL_TO", "").strip()
    from_name = env.get("EMAIL_FROM_NAME", "A股顶底监控系统V3").strip()

    if not (host and user and password and to_raw):
        log("SKIP SMTP email: SMTP_HOST/SMTP_USER/SMTP_PASS/EMAIL_TO not fully configured in .env")
        return False

    recipients = [x.strip() for x in to_raw.split(",") if x.strip()]

    # mixed (body + attachments) -> related (html + inline cid images)
    msg_root = MIMEMultipart("mixed")
    msg_root["Subject"] = Header(subject, "utf-8")
    msg_root["From"] = formataddr((str(Header(from_name, "utf-8")), user))
    msg_root["To"] = ", ".join(recipients)

    msg_related = MIMEMultipart("related")
    msg_related.attach(MIMEText(html_body, "html", "utf-8"))

    for key, cid in (("console", "snap_console"), ("overview", "snap_overview")):
        img_path = snapshots.get(key)
        if not img_path or not img_path.exists():
            continue
        raw = img_path.read_bytes()
        # Inline image
        inline_img = MIMEImage(raw, _subtype="png")
        inline_img.add_header("Content-ID", f"<{cid}>")
        inline_img.add_header("Content-Disposition", "inline", filename=img_path.name)
        msg_related.attach(inline_img)
        # Also attach downloadable PNG copy
        attach_img = MIMEImage(raw, _subtype="png")
        attach_img.add_header("Content-Disposition", "attachment", filename=img_path.name)
        msg_root.attach(attach_img)

    msg_root.attach(msg_related)

    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=30) as srv:
            srv.login(user, password)
            srv.sendmail(user, recipients, msg_root.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=30) as srv:
            srv.starttls()
            srv.login(user, password)
            srv.sendmail(user, recipients, msg_root.as_string())

    log(f"OK   SMTP email delivered to {recipients} (with {len(snapshots)} inline + attached PNG snapshots).")
    return True


def sync_data_to_github(trade_date: str) -> bool:
    """
    Commit and push refreshed data/ CSVs to origin/main so GitHub Pages updates immediately
    using mainland-China AKShare data (dual insurance alongside cloud GitHub Actions cron).
    Strictly stages data/ only; never touches .env or code files.
    """
    try:
        # Check if data/ has any unstaged/untracked changes
        st = subprocess.run(
            ["git", "status", "--porcelain", "data/"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if st.returncode != 0 or not st.stdout.strip():
            log("INFO Git sync: no new changes in data/ to push.")
            return False

        subprocess.run(["git", "add", "data/"], cwd=str(ROOT), check=True, timeout=15)
        diff_chk = subprocess.run(
            ["git", "diff", "--cached", "--quiet", "--", "data/"],
            cwd=str(ROOT),
            timeout=15,
        )
        if diff_chk.returncode == 0:
            log("INFO Git sync: data/ staged diff is empty.")
            return False

        subprocess.run(
            ["git", "commit", "-m", f"data: local daily refresh {trade_date}", "--", "data/"],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        git_env = dict(os.environ)
        git_env["GIT_TERMINAL_PROMPT"] = "0"
        git_env["GCM_INTERACTIVE"] = "never"

        # Rebase cleanly onto origin/main in case cloud Actions committed earlier
        subprocess.run(
            ["git", "pull", "--rebase", "--autostash", "origin", "main"],
            cwd=str(ROOT),
            env=git_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        push = subprocess.run(
            ["git", "push", "origin", "main"],
            cwd=str(ROOT),
            env=git_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if push.returncode == 0:
            log(f"OK   Synced refreshed data/ ({trade_date}) to GitHub -> Pages auto-deploy triggered.")
            return True
        log(f"WARN Git push failed (Pages cloud cron will still run as backup): {push.stderr.strip()[:200]}")
        return False
    except Exception as exc:
        log(f"WARN Git sync skipped: {exc}")
        return False


def run_daily_push(
    refresh: bool = True,
    force: bool = False,
    dry_run: bool = False,
    fast: bool = False,
) -> int:
    log("=" * 60)
    log(f"Start daily_push (refresh={refresh}, force={force}, dry_run={dry_run}, fast={fast})")
    env = load_env()
    prev_state = load_state()

    payload_file = OUT_DIR / "monitor_payload.json"
    if fast and payload_file.exists():
        log("Step 1-2/4: Reusing existing monitor_payload.json (--fast).")
        payload = json.loads(payload_file.read_text(encoding="utf-8"))
    else:
        if refresh:
            log("Step 1/4: Refreshing latest AKShare datasets...")
            collect_all(force=True)
        else:
            log("Step 1/4: Using cached local datasets (--no-refresh).")

        log("Step 2/4: Running V3/V2 models & generating standalone dashboard...")
        bt_res = run_full_backtest()
        payload = enrich_monitor_payload(bt_res)
        render_dashboard_and_pngs(bt_res)

    trade_date = payload["market"]["date"]
    today_str = dt.date.today().strftime("%Y-%m-%d")

    # Trading-day guard & deduplication (in production scheduled runs)
    if not force and not dry_run:
        if trade_date != today_str:
            log(f"SKIP: Today ({today_str}) is not a completed trading day (latest market date={trade_date}).")
            return 0
        if prev_state.get("last_pushed_trade_date") == trade_date:
            log(f"SKIP: Already pushed for trade date {trade_date}. Nothing to do.")
            return 0

    changes = detect_state_changes(payload, prev_state)
    always_daily = env.get("PUSH_ALWAYS_DAILY", "true").lower() in ("1", "true", "yes")
    if not force and not dry_run and not always_daily and not changes:
        log(f"SKIP: PUSH_ALWAYS_DAILY=false and no index state transition on {trade_date}.")
        return 0

    pages_url = env.get("PAGES_URL", "").strip() or "https://wengzhangyue.github.io/ashare-top-bottom-monitor/"
    auto_git_push = env.get("AUTO_GIT_PUSH_DATA", "true").lower() in ("1", "true", "yes")
    if refresh and not fast and not dry_run and auto_git_push:
        log("Step 2.5/4: Syncing refreshed data/ to GitHub for Pages auto-update...")
        sync_data_to_github(trade_date)

    log(f"Step 3/4: Capturing high-DPI PNG snapshots for {trade_date}...")
    snapshots = capture_daily_snapshots(trade_date)
    for k, p in snapshots.items():
        log(f"  snapshot[{k}] -> {p} ({p.stat().st_size:,} bytes)")

    subject, color = build_subject_and_header(payload, changes)
    email_html = build_email_html(
        payload,
        changes,
        subject,
        has_overview=("overview" in snapshots),
        pages_url=pages_url,
    )

    # Optional Feishu image upload (graceful fallback if upload fails)
    feishu_img_keys: List[Tuple[str, str]] = []
    if not dry_run and env.get("FEISHU_APP_ID") and env.get("FEISHU_APP_SECRET"):
        for k, title in (("console", "今日监控总控台与31行业热力图"), ("overview", "沪深300 V3顶底走势与净值")):
            if k in snapshots:
                try:
                    ik = upload_feishu_image(env["FEISHU_APP_ID"], env["FEISHU_APP_SECRET"], snapshots[k])
                    if ik:
                        feishu_img_keys.append((title, ik))
                except Exception as exc:
                    log(f"WARN Feishu image upload exception ({k}): {exc}")

    feishu_card = build_feishu_card(
        payload,
        changes,
        subject,
        color,
        feishu_img_keys,
        pages_url=pages_url,
    )

    if dry_run:
        preview_email = OUT_DIR / "snapshots" / f"{trade_date}_email_preview.html"
        preview_feishu = OUT_DIR / "snapshots" / f"{trade_date}_feishu_card.json"
        preview_email.write_text(email_html, encoding="utf-8")
        preview_feishu.write_text(json.dumps(feishu_card, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"DRY-RUN complete. Subject: {subject}")
        log(f"  Email preview : {preview_email}")
        log(f"  Feishu card   : {preview_feishu}")
        return 0

    log("Step 4/4: Delivering to Feishu + Email...")
    feishu_ok = False
    email_ok = False
    errors: List[str] = []

    try:
        feishu_ok = send_feishu(env, feishu_card)
    except Exception as exc:
        log(f"ERROR Feishu push failed: {exc}")
        errors.append(f"Feishu: {exc}")

    try:
        email_ok = send_email_smtp(env, subject, email_html, snapshots)
    except Exception as exc:
        log(f"ERROR SMTP email failed: {exc}")
        errors.append(f"Email: {exc}")

    if feishu_ok or email_ok:
        new_state = {
            "last_pushed_trade_date": trade_date,
            "last_pushed_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "feishu_ok": feishu_ok,
            "email_ok": email_ok,
            "subject": subject,
            "index_states": {idx["code"]: idx["state_label"] for idx in payload["indices"]},
        }
        save_state(new_state)
        log(f"DONE: State saved (feishu_ok={feishu_ok}, email_ok={email_ok}).")
    else:
        log("WARN: Neither Feishu nor Email was sent. Please check .env configuration or errors above.")

    return 1 if errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily scheduled Feishu + Email snapshot pusher")
    parser.add_argument("--no-refresh", action="store_true", help="Skip AKShare network refresh (use cache)")
    parser.add_argument("--force", action="store_true", help="Bypass trading-day & duplicate-push guards")
    parser.add_argument("--dry-run", action="store_true", help="Generate snapshots & preview payloads without sending")
    parser.add_argument("--fast", action="store_true", help="Reuse latest cached payload & snapshots for fast push test")
    args = parser.parse_args()
    sys.exit(run_daily_push(refresh=not args.no_refresh, force=args.force, dry_run=args.dry_run, fast=args.fast))


if __name__ == "__main__":
    main()

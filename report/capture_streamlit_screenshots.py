"""Launch Streamlit headlessly and capture high-DPI screenshots of all 4 AgriMind tabs."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "report" / "figures"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def wait_for_server(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit server did not become ready at {url}")


def wait_idle(page, timeout: int = 35000) -> None:
    page.wait_for_timeout(600)
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=timeout)
    except Exception:
        pass
    page.wait_for_timeout(800)


def capture_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    port = 8503
    url = f"http://localhost:{port}"

    env = os.environ.copy()
    env.pop("GROQ_API_KEY", None)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_server(url)
        with sync_playwright() as p:
            launch_kwargs = {"headless": True}
            if Path(CHROME_PATH).exists():
                launch_kwargs["executable_path"] = CHROME_PATH
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1400, "height": 950}, device_scale_factor=2)
            page.goto(url, wait_until="networkidle")
            wait_idle(page)

            # Tab 1: Diagnose — pick a sample leaf from selectbox
            sb = page.locator('[data-testid="stSelectbox"] input').first
            sb.click()
            page.wait_for_timeout(400)
            page.keyboard.press("ArrowDown")
            page.keyboard.press("Enter")
            page.wait_for_selector("text=Predicted Condition:", timeout=30000)
            wait_idle(page)
            page.screenshot(path=str(FIG_DIR / "ui_tab1_diagnose.png"), full_page=False)
            print("Saved ui_tab1_diagnose.png")

            # Tab 2: Crop Advisor
            page.get_by_role("tab", name="🌾 Crop Advisor").click()
            wait_idle(page)
            page.get_by_role("button", name="Recommend Best Crop").click()
            page.wait_for_selector("text=Recommended Crop:", timeout=30000)
            wait_idle(page)
            page.screenshot(path=str(FIG_DIR / "ui_tab2_crop_advisor.png"), full_page=False)
            print("Saved ui_tab2_crop_advisor.png")

            # Tab 3: Irrigation Planner
            page.get_by_role("tab", name="💧 Irrigation Planner").click()
            wait_idle(page)
            page.get_by_role("button", name="Simulate 120-Day Season").click()
            page.wait_for_selector("text=PPO Cumulative Reward", timeout=30000)
            wait_idle(page)
            page.screenshot(path=str(FIG_DIR / "ui_tab3_irrigation_planner.png"), full_page=False)
            print("Saved ui_tab3_irrigation_planner.png")

            # Tab 4: Ask AgriMind
            page.get_by_role("tab", name="🤖 Ask AgriMind").click()
            wait_idle(page)
            chat_box = page.locator('[data-testid="stChatInputTextArea"]')
            chat_box.fill("How do I treat tomato early blight?")
            chat_box.press("Enter")
            page.wait_for_selector("text=tomato_early_blight.md", timeout=35000)
            wait_idle(page)
            page.screenshot(path=str(FIG_DIR / "ui_tab4_ask_agrimind.png"), full_page=False)
            print("Saved ui_tab4_ask_agrimind.png")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    capture_all()

"""Optional browser regression test. Run after build:offline with Python Playwright and Chromium."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


html = Path(__file__).resolve().parents[1] / "dist" / "WeightLab.html"
with sync_playwright() as playwright, TemporaryDirectory() as temp:
    browser = playwright.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page(offline=True, viewport={"width": 1280, "height": 800})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    # Give the single-file app a secure context for export without a server.
    page.route("http://localhost/", lambda route: route.fulfill(
        content_type="text/html", body=html.read_text(encoding="utf8")
    ))
    page.goto("http://localhost/")

    def click(label):
        page.get_by_role("button", name=label, exact=True).click()

    click("Quick guide")
    click("Got it")
    page.get_by_label("Search tensors").fill("attention key")
    click("Attention key, layer 0")
    click("Numbers")
    page.locator("canvas").press("ArrowRight")
    reading = page.locator("#weight-reading")
    expect(reading).to_contain_text("Column 1")
    original = reading.text_content()
    click("Edit value")
    page.get_by_label("New weight").fill("1e90")
    expect(page.get_by_role("button", name="Apply", exact=True)).to_be_disabled()
    page.get_by_label("New weight").fill("-0.5")
    click("Apply")
    click("Undo edit")
    expect(reading).to_have_text(original)
    click("Redo edit")
    click("Advanced studio")
    page.get_by_role("link", name="Back to Explore").click()
    expect(reading).to_contain_text("-0.500000")
    click("Export copy")
    click("Check copy")
    with page.expect_download() as download:
        click("Save copy")
    saved = Path(temp) / "copy.safetensors"
    download.value.save_as(saved)
    data = saved.read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    tensor = json.loads(data[8:start])["layers.0.self_attn.k_proj.weight"]
    offset = start + tensor["data_offsets"][0] + 2  # row 0, column 1
    assert tensor["dtype"] == "BF16" and data[offset:offset + 2] == b"\x00\xbf"
    click("Close export modal")
    click("Undo edit")
    page.set_viewport_size({"width": 375, "height": 812})
    with page.expect_file_chooser() as chooser:
        click("Open model")
    chooser.value.set_files(saved)
    expect(page.locator("h1")).to_contain_text("copy")
    click("Tensors")
    page.get_by_role("dialog").get_by_role("button", name="Attention key, layer 0").click()
    page.locator("canvas").press("ArrowRight")
    expect(reading).to_contain_text("-0.500000")
    assert not errors, errors
    browser.close()

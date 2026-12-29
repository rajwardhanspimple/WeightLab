"""Smoke-test the published directory or a local static server with Chromium."""
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright, expect

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:4971/"
with sync_playwright() as pw, TemporaryDirectory() as work:
    browser = pw.chromium.launch(executable_path=shutil.which('chromium'))
    page = browser.new_page()
    page.set_default_timeout(10000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("response", lambda res: errors.append(res.url) if res.status >= 400 else None)
    page.goto(url)
    value = page.locator("#value")
    expect(value).to_have_text("+0.10791015625")
    for width in (320, 375, 768, 900, 1440):
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        page.locator("#flipSign").click()
        expect(value).to_have_text("-0.10791015625")
        page.locator("canvas").press("ArrowRight")
        expect(page.locator("#position")).to_contain_text("Column 35")
        page.locator("#reset").click()
        expect(value).to_have_text("+0.10791015625")
    canvas = page.locator("canvas")
    box = canvas.bounding_box()
    canvas.click(position={"x": box["width"] / 2, "y": box["height"] * 92 / 455})
    expect(page.locator("#position")).to_contain_text("Row 20 · Column 30")
    page.locator("summary").first.click()
    expect(page.locator("details p").first).to_be_visible()
    with page.expect_download() as dl:
        page.get_by_role("link", name="Download offline").click()
    saved = Path(work) / "WeightLab.html"
    dl.value.save_as(saved)
    assert saved.read_bytes() == Path("dist/site/WeightLab.html").read_bytes()
    page.get_by_role("link", name="Open WeightLab", exact=True).click()
    expect(page.locator("h1")).to_contain_text("VisionPatch")
    expect(page.locator("#weight-reading")).to_contain_text("0.107910")
    assert not errors, errors
    browser.close()
    print("Landing page, controls, download, app and sample matched at", url)

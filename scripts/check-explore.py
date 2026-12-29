"""Optional browser regression test. Run after build:offline with Python Playwright and Chromium."""
import json
import shutil
import struct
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
    click("Review edits")
    expect(page.get_by_role("listitem")).to_contain_text("Attention key, layer 0")
    click("Undo")
    expect(page.get_by_text("All edits undone.", exact=False)).to_be_visible()
    page.keyboard.press("Escape")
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
    tensor = json.loads(data[8:start])["model.layers.0.self_attn.k_proj.weight"]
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

    def open_fixture(name, tensors, payload):
        header = json.dumps(tensors).encode()
        header += b" " * (-len(header) % 8)
        source = Path(temp) / f"{name}.safetensors"
        source.write_bytes(struct.pack("<Q", len(header)) + header + payload)
        with page.expect_file_chooser() as chooser:
            click("Open model")
        chooser.value.set_files(source)
        expect(page.locator("h1")).to_contain_text(name)
        return source

    dialog = page.get_by_role("dialog")

    def pick_tensor(name):
        click("Tensors")
        dialog.get_by_role("button", name=name, exact=True).click()

    # Both pairs collapse or overflow in the Float32 heatmap preview.
    open_fixture("precision", {
        "large": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]},
        "tiny": {"dtype": "F64", "shape": [2], "data_offsets": [16, 32]},
    }, struct.pack("<2q2d", 9007199254740992, 9007199254740993, 1e100, -1e-99))
    for name, first, second in [
        ("large", "9007199254740992", "9007199254740993"),
        ("tiny", "1e+100", "-1e-99"),
    ]:
        pick_tensor(name)
        expect(reading).to_contain_text(first)
        page.locator("canvas").press("ArrowRight")
        expect(reading).to_contain_text(second)
        expect(page.locator(".wm-tip")).to_have_text(second)
        expect(page.get_by_role("button", name="Edit value")).to_have_count(0)
        click("Numbers")
        expect(reading).to_contain_text(second)

    # A repeated row/column on different slices must round-trip to its own bytes.
    payload = struct.pack("<12f2H", *range(12), 0, 0)
    source = open_fixture("slices", {
        "cube": {"dtype": "F32", "shape": [2, 2, 3], "data_offsets": [0, 48]},
        "pair": {"dtype": "BF16", "shape": [2], "data_offsets": [48, 52]},
    }, payload)
    original_bytes = source.read_bytes()

    def change(number):
        click("Edit value")
        page.get_by_label("New weight").fill(number)
        click("Apply")

    pick_tensor("cube")
    click("Go to weight")
    go = dialog.get_by_role("button", name="Go to weight")
    row = dialog.get_by_label("Row", exact=True)
    expect(row).to_be_focused()
    for invalid in ["", "-1", "0.5", "2"]:
        row.fill(invalid)
        expect(go).to_be_disabled()
    row.fill("1")
    dialog.get_by_label("Column", exact=True).fill("2")
    layer = dialog.get_by_label("Slice", exact=True)
    layer.fill("2")
    expect(go).to_be_disabled()
    layer.fill("1")
    layer.press("Enter")
    expect(page.locator("canvas")).to_be_focused()
    expect(reading).to_contain_text("11.000000")
    change("-2")
    page.get_by_label("Slice", exact=True).fill("0")
    page.get_by_label("Slice", exact=True).press("Enter")
    expect(reading).to_contain_text("5.000000")
    change("500")
    pick_tensor("pair")
    change("0.444")

    page.set_viewport_size({"width": 320, "height": 680})
    click("Review edits")
    entries = dialog.get_by_role("listitem")
    expect(entries).to_have_count(3)
    for region in [dialog, page.locator(".wx-history")]:
        assert region.evaluate("node => node.scrollWidth <= node.clientWidth")
    expect(entries.first).to_contain_text("0.443359375")  # actual BF16 value
    click("Undo")
    expect(entries).to_have_count(2)
    click("Redo")
    expect(entries).to_have_count(3)
    entries.last.get_by_role("button").click()
    expect(reading).to_contain_text("Row 1 · Column 2 · Slice 1")
    expect(reading).to_contain_text("-2.000000")
    click("Restore original")
    expect(reading).to_contain_text("11.000000")
    click("Undo edit")
    expect(reading).to_contain_text("-2.000000")
    click("Redo edit")
    expect(reading).to_contain_text("11.000000")
    click("Review edits")
    entries.last.get_by_role("button").click()
    expect(reading).to_contain_text("11.000000")  # navigation never replays the old edit
    click("Export copy")
    click("Check copy")
    with page.expect_download() as download:
        click("Save copy")
    result = Path(temp) / "restored.safetensors"
    download.value.save_as(result)
    data = result.read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    tensors = json.loads(data[8:start])
    cube = start + tensors["cube"]["data_offsets"][0]
    pair = start + tensors["pair"]["data_offsets"][0]
    assert data[cube:cube + 48] == struct.pack("<12f", *range(5), 500, *range(6, 12))
    assert data[pair:pair + 4] == struct.pack("<2H", 0x3ee3, 0)
    assert source.read_bytes() == original_bytes
    assert not errors, errors
    browser.close()

"""Exercise native Android widgets in a disposable emulator via ADB."""
import pathlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

out = pathlib.Path(sys.argv[1])


def adb(*args):
    return subprocess.check_output(["adb", *args], timeout=60)


def capture(name):
    (out / (name + ".png")).write_bytes(adb("exec-out", "screencap", "-p"))


def find(label, click=False):
    for _ in range(8):
        adb("shell", "uiautomator", "dump", "/sdcard/window.xml")
        tree = ET.fromstring(adb("exec-out", "cat", "/sdcard/window.xml"))
        for node in tree.iter("node"):
            if node.get("text", "").lower().startswith(label.lower()):
                if click:
                    x, y, right, bottom = map(int, re.findall(r"\d+", node.get("bounds")))
                    adb("shell", "input", "tap", str((x+right)//2), str((y+bottom)//2))
                return
        time.sleep(1)
    capture("failure")
    raise RuntimeError("Missing control or value: " + label)


adb("shell", "am", "start", "-W", "-n", "org.weightlab/.Explore")
find("0.032958984375")
capture("qwen")
find("Edit value", True)
adb("shell", "input", "keyevent", "KEYCODE_MOVE_END")
adb("shell", "input", "keyevent", *(["KEYCODE_DEL"] * 16))
adb("shell", "input", "text", "0.5")
find("Check value", True)
find("Apply", True)
find("0.5")
find("Undo", True)
find("0.032958984375")
find("Redo", True)
find("0.5")
find("Restore", True)
find("0.032958984375")
adb("shell", "input", "swipe", "6", "650", "6", "150", "300")
find("Advanced Studio", True)
find("Open Studio", True)
time.sleep(12)
capture("studio")
assert adb("shell", "pidof", "org.weightlab:studio").strip()
assert b"QtActivity" in adb("shell", "dumpsys", "window", "windows")

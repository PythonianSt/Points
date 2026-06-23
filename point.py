import streamlit as st
from openai import OpenAI
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates
import base64
import io
import json
import re

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="AI Second Checker จุดกดบำบัดปวด",
    layout="wide"
)

MODEL = st.secrets.get("OPENAI_MODEL", "gpt-4.1-mini")

# =========================
# UTILITIES
# =========================
def clamp(value, low, high):
    return max(low, min(high, value))

def image_to_base64(img: Image.Image):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def resize_for_display(img: Image.Image, max_width=900):
    img = img.convert("RGB")
    w, h = img.size
    if w <= max_width:
        return img
    new_h = int(h * max_width / w)
    return img.resize((max_width, new_h))

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("AI ไม่ได้ตอบเป็น JSON")
    return json.loads(match.group(0))

def draw_grid(draw, w, h, rows=10, cols=10):
    for i in range(1, cols):
        x = int(w * i / cols)
        draw.line((x, 0, x, h), fill=(190, 190, 190), width=1)

    for j in range(1, rows):
        y = int(h * j / rows)
        draw.line((0, y, w, y), fill=(190, 190, 190), width=1)

    letters = "ABCDEFGHIJ"
    for c in range(cols):
        x = int(w * (c + 0.5) / cols)
        draw.text((x - 6, 5), letters[c], fill="blue")

    for r in range(rows):
        y = int(h * (r + 0.5) / rows)
        draw.text((5, y - 6), str(r + 1), fill="blue")

def draw_result(img, original_x, original_y, adjusted_x, adjusted_y, label="AI suggested point"):
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    draw_grid(draw, w, h)

    def to_pixel(xp, yp):
        x = int(clamp(xp, 5, 95) / 100 * w)
        y = int(clamp(yp, 5, 95) / 100 * h)
        return x, y

    ox, oy = to_pixel(original_x, original_y)
    ax, ay = to_pixel(adjusted_x, adjusted_y)

    r = max(12, int(min(w, h) * 0.025))

    # Original point = orange
    draw.ellipse((ox-r, oy-r, ox+r, oy+r), outline="orange", width=5)
    draw.text((ox + r + 5, oy - r), "จุดเดิม", fill="orange")

    # AI adjusted point = red
    draw.ellipse((ax-r, ay-r, ax+r, ay+r), outline="red", width=5)
    draw.text((ax + r + 5, ay - r), label, fill="red")

    # Line between points
    draw.line((ox, oy, ax, ay), fill="red", width=3)

    return img

def call_gpt_second_checker(img_b64, body_part, pain_note, x_percent, y_percent):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    prompt = f"""
คุณเป็นผู้ช่วยแพทย์ในการตรวจทานตำแหน่งจุดกด/trigger point บนภาพถ่าย
ผู้ใช้เป็นแพทย์หรือเจ้าหน้าที่ที่ทำเครื่องหมายจุดไว้ก่อนแล้ว
AI มีหน้าที่เป็น second checker เท่านั้น ไม่ใช่ผู้ตัดสินสุดท้าย

บริเวณที่ปวด: {body_part}
อาการ: {pain_note}
จุดที่คนเลือกไว้: x={x_percent:.1f}%, y={y_percent:.1f}%

โปรดประเมินว่า:
1. จุดนี้เหมาะสมหรือไม่
2. ถ้าควรขยับ ให้ขยับไม่เกิน 10% ของภาพ
3. หลีกเลี่ยง anterior neck, carotid triangle, midline spine, chest over heart, แผล, ผื่น, บวมแดง
4. ถ้าภาพไม่ชัด ให้คงจุดเดิม และบอกว่าไม่มั่นใจ
5. อย่าวินิจฉัยโรคร้ายแรงจากภาพ
6. ให้ตอบเป็น JSON เท่านั้น

JSON format:
{{
  "confidence": 0.0,
  "assessment": "สรุปสั้น ๆ",
  "keep_or_move": "keep หรือ move",
  "original_x": {x_percent:.1f},
  "original_y": {y_percent:.1f},
  "adjusted_x": 50.0,
  "adjusted_y": 50.0,
  "move_direction": "ไม่ขยับ / ขยับขึ้นเล็กน้อย / ขยับลงซ้าย ฯลฯ",
  "reason": "เหตุผล",
  "suggested_point_name": "ชื่อจุดหรือกล้ามเนื้อ",
  "estim_advice": "คำแนะนำใช้เครื่องกระตุ้นไฟฟ้าแบบปลอดภัย",
  "avoid": ["ตำแหน่งที่ควรหลีกเลี่ยง"],
  "red_flags": ["อาการที่ควรส่งแพทย์/งดทำ"],
  "aftercare": "คำแนะนำหลังทำ"
}}

ข้อบังคับ:
- adjusted_x และ adjusted_y ต้องอยู่ระหว่าง 5 ถึง 95
- ถ้าไม่แน่ใจ ให้ adjusted_x/y เท่ากับ original_x/y
"""

    response = client.responses.create(
        model=MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{img_b64}"
                    }
                ]
            }
        ]
    )

    return response.output_text

# =========================
# UI
# =========================
st.title("📍 Human-first AI-second Checker จุดกดบำบัดปวด")
st.caption("ถ่ายภาพ → คนแตะจุดก่อน → AI ช่วยตรวจทานว่าควรขยับหรือไม่ | ไม่มีการบันทึกข้อมูล")

st.warning("""
ใช้เพื่อช่วยแพทย์/เจ้าหน้าที่เท่านั้น ไม่ใช่การวินิจฉัยหรือสั่งรักษาอัตโนมัติ  
หลีกเลี่ยงการใช้เครื่องกระตุ้นไฟฟ้าในผู้มี pacemaker, ตั้งครรภ์บริเวณต้องห้าม, ผิวหนังติดเชื้อ/แผลเปิด,
สงสัยกระดูกหัก, มีชา/อ่อนแรง, ปวดหน้าอก, หรืออาการฉุกเฉิน
""")

body_part = st.selectbox(
    "เลือกบริเวณที่ปวด",
    [
        "คอ-บ่า-สะบัก",
        "ไหล่",
        "หลังส่วนบน",
        "หลังส่วนล่าง",
        "สะโพก",
        "ต้นขา",
        "เข่า",
        "น่อง",
        "ข้อเท้า/เท้า",
        "แขน/ศอก/ข้อมือ",
        "อื่น ๆ"
    ]
)

pain_note = st.text_area(
    "อธิบายอาการสั้น ๆ",
    placeholder="เช่น ปวดสะบักซ้าย 3 เดือน ปวดเวลาใช้คอม ไม่มีชา ไม่มีอ่อนแรง"
)

uploaded = st.camera_input("📷 ถ่ายภาพบริเวณที่ปวด")

if uploaded:
    original_img = Image.open(uploaded).convert("RGB")
    display_img = resize_for_display(original_img)

    st.subheader("1) แตะตำแหน่งจุดที่ต้องการตรวจทาน")
    st.caption("แตะบนภาพ 1 จุด หรือใช้ slider สำรองด้านล่าง")

    coords = streamlit_image_coordinates(display_img, key="point_picker")

    use_slider = st.checkbox("ใช้ Slider แทนการแตะภาพ", value=False)

    if coords and not use_slider:
        x_percent = coords["x"] / display_img.width * 100
        y_percent = coords["y"] / display_img.height * 100
    else:
        colx, coly = st.columns(2)
        with colx:
            x_percent = st.slider("X ตำแหน่งแนวนอน (%)", 5.0, 95.0, 50.0, 0.5)
        with coly:
            y_percent = st.slider("Y ตำแหน่งแนวตั้ง (%)", 5.0, 95.0, 50.0, 0.5)

    x_percent = clamp(float(x_percent), 5, 95)
    y_percent = clamp(float(y_percent), 5, 95)

    preview = draw_result(
        display_img.copy(),
        x_percent,
        y_percent,
        x_percent,
        y_percent,
        label="จุดที่เลือก"
    )

    st.image(preview, caption=f"จุดที่เลือก: X={x_percent:.1f}%, Y={y_percent:.1f}%", use_container_width=True)

    st.subheader("2) ให้ AI ตรวจทานตำแหน่ง")

    if st.button("🔎 วิเคราะห์ว่าควรขยับจุดหรือไม่"):
        with st.spinner("AI กำลังตรวจทานตำแหน่ง..."):
            try:
                img_b64 = image_to_base64(display_img)
                raw = call_gpt_second_checker(
                    img_b64,
                    body_part,
                    pain_note,
                    x_percent,
                    y_percent
                )

                result = extract_json(raw)

                adjusted_x = clamp(float(result.get("adjusted_x", x_percent)), 5, 95)
                adjusted_y = clamp(float(result.get("adjusted_y", y_percent)), 5, 95)

                final_img = draw_result(
                    display_img.copy(),
                    x_percent,
                    y_percent,
                    adjusted_x,
                    adjusted_y,
                    label=result.get("suggested_point_name", "AI แนะนำ")
                )

                col1, col2 = st.columns([1.2, 1])

                with col1:
                    st.image(final_img, caption="ภาพเปรียบเทียบ: จุดเดิม vs จุดที่ AI แนะนำ", use_container_width=True)

                with col2:
                    st.subheader("ผลตรวจทาน")
                    st.write("**ความมั่นใจ:**", result.get("confidence", ""))
                    st.write("**สรุป:**", result.get("assessment", ""))
                    st.write("**แนะนำ:**", result.get("keep_or_move", ""))
                    st.write("**ทิศทาง:**", result.get("move_direction", ""))
                    st.write("**เหตุผล:**", result.get("reason", ""))
                    st.write("**จุด/กล้ามเนื้อ:**", result.get("suggested_point_name", ""))

                    st.subheader("คำแนะนำเครื่องกระตุ้นไฟฟ้า")
                    st.info(result.get("estim_advice", ""))

                    st.subheader("หลีกเลี่ยง")
                    for item in result.get("avoid", []):
                        st.write("🚫", item)

                    st.subheader("Red flags")
                    for item in result.get("red_flags", []):
                        st.write("⚠️", item)

                    st.subheader("หลังทำ")
                    st.success(result.get("aftercare", ""))

                with st.expander("ดู JSON ดิบจาก AI"):
                    st.json(result)

            except Exception as e:
                st.error(f"เกิดข้อผิดพลาด: {e}")

else:
    st.info("กรุณาถ่ายภาพก่อน")

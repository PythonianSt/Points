import streamlit as st
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont
import base64, io, json, re

st.set_page_config(page_title="AI จุดกดบำบัดปวด", layout="wide")

st.title("📍 AI ช่วยกำหนดจุดกดบำบัดอาการปวด")
st.caption("ไม่มีการเก็บข้อมูล: ภาพใช้วิเคราะห์ในหน้านี้เท่านั้น")

st.warning("""
เครื่องมือนี้ใช้เพื่อช่วยแพทย์/เจ้าหน้าที่พิจารณาจุดกดเท่านั้น 
ไม่ควรใช้กับผู้ป่วยที่มีแผลเปิด, ผิวหนังติดเชื้อ, เนื้องอก, กระดูกหักสงสัย, ชา/อ่อนแรง,
pacemaker, ตั้งครรภ์บริเวณต้องห้าม, หรือปวดหน้าอก/อาการฉุกเฉิน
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
    placeholder="เช่น ปวดสะบักซ้าย 3 เดือน ปวดเวลาใช้คอมพิวเตอร์ ไม่มีชา ไม่มีอ่อนแรง"
)

uploaded = st.camera_input("ถ่ายภาพบริเวณที่ปวด")

def image_to_base64(img: Image.Image):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("ไม่พบ JSON จาก AI")
    return json.loads(match.group(0))

def call_gpt(img_b64, body_part, pain_note):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    prompt = f"""
คุณเป็นผู้ช่วยแพทย์ในการระบุตำแหน่งกดจุด/trigger point บนภาพถ่ายร่างกาย
เพื่อใช้ร่วมกับเครื่องกระตุ้นไฟฟ้าแบบอ่อน โดยต้องปลอดภัยและไม่มั่นใจเกินจริง

บริเวณที่ปวด: {body_part}
อาการ: {pain_note}

ให้ตอบเป็น JSON เท่านั้น ห้ามมี markdown:
{{
  "assessment": "สรุปความเป็นไปได้สั้น ๆ",
  "red_flags": ["ข้อควรระวังหรือเหตุผลที่ควรส่งแพทย์"],
  "points": [
    {{
      "label": "ชื่อจุด เช่น Upper trapezius TP / SI11 / Rhomboid TP",
      "x": 50,
      "y": 40,
      "reason": "เหตุผลสั้น ๆ",
      "pressure": "กดเบา/กลาง/หลีกเลี่ยงแรง",
      "estim": "คำแนะนำวาง electrode แบบปลอดภัย"
    }}
  ],
  "avoid": ["ตำแหน่งที่ควรหลีกเลี่ยง"],
  "aftercare": "คำแนะนำหลังทำ"
}}

กติกา:
- x,y เป็นเปอร์เซ็นต์ของภาพ 0-100
- ให้ไม่เกิน 5 จุด
- หลีกเลี่ยง carotid triangle, anterior neck, chest over heart, spine ตรงกลาง, แผล/ผื่น/บวมแดง
- ถ้าภาพไม่ชัด ให้บอกว่าภาพไม่ชัดและให้ points ว่าง
- ไม่วินิจฉัยโรคร้ายแรงจากภาพ
"""

    response = client.responses.create(
        model="gpt-5.4-mini",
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

def draw_points(img: Image.Image, points):
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for i, p in enumerate(points, start=1):
        x = int(p["x"] / 100 * w)
        y = int(p["y"] / 100 * h)
        r = max(10, int(min(w, h) * 0.025))

        draw.ellipse((x-r, y-r, x+r, y+r), outline="red", width=5)
        draw.text((x+r+5, y-r), f"{i}. {p['label']}", fill="red")

    return img

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="ภาพต้นฉบับ", use_container_width=True)

    if st.button("🔎 ให้ AI กำหนดจุดกด"):
        with st.spinner("กำลังวิเคราะห์ภาพ..."):
            try:
                img_b64 = image_to_base64(img)
                raw = call_gpt(img_b64, body_part, pain_note)
                result = extract_json(raw)

                points = result.get("points", [])
                marked_img = draw_points(img.copy(), points)

                col1, col2 = st.columns(2)
                with col1:
                    st.image(marked_img, caption="ภาพที่ AI ระบุตำแหน่งจุดกด", use_container_width=True)
                with col2:
                    st.subheader("ผลวิเคราะห์")
                    st.write(result.get("assessment", ""))

                    st.subheader("จุดที่เสนอ")
                    for i, p in enumerate(points, start=1):
                        st.markdown(f"""
**{i}. {p.get("label","")}**  
เหตุผล: {p.get("reason","")}  
แรงกด: {p.get("pressure","")}  
เครื่องกระตุ้นไฟฟ้า: {p.get("estim","")}
""")

                    st.subheader("Red flags / ข้อควรระวัง")
                    for r in result.get("red_flags", []):
                        st.write("⚠️", r)

                    st.subheader("หลีกเลี่ยง")
                    for a in result.get("avoid", []):
                        st.write("🚫", a)

                    st.info(result.get("aftercare", ""))

            except Exception as e:
                st.error(f"เกิดข้อผิดพลาด: {e}")
else:
    st.info("กรุณาถ่ายภาพบริเวณที่ปวดก่อน")
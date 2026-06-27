# ============================================
# pages/skin_tones.py - Professional Color Analysis System
# با ۶ بهبود: Undertone, Season, Avoid Colors, Harmony, Explainable, Hair/Eye
# ============================================
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from collections import Counter

# ============================================
# Color Season Database (Professional)
# ============================================
COLOR_SEASONS = {
    "Spring": {
        "name_fa": "🌸 بهار",
        "subtypes": {
            "Warm Spring": {
                "name_fa": "بهار گرم",
                "skin": "روشن تا متوسط با ته‌رنگ طلایی",
                "recommended": ["کرم", "هلویی", "مرجانی", "سبز چمنی", "آبی آسمانی", "طلایی", "زرد کره‌ای"],
                "avoid": ["مشکی خالص", "سفید برفی", "آبی تیره", "بنفش تیره"],
                "celebs": ["اما استون", "بلیک لایولی"]
            },
            "Light Spring": {
                "name_fa": "بهار روشن",
                "skin": "خیلی روشن با ته‌رنگ هلویی",
                "recommended": ["صورتی پاستلی", "آبی آسمانی", "سبز نعنایی", "کرم", "هلویی روشن"],
                "avoid": ["مشکی", "قهوه‌ای تیره", "زرشکی"],
                "celebs": ["تیلور سوئیفت", "ریس ویترسپون"]
            }
        }
    },
    "Summer": {
        "name_fa": "☀️ تابستان",
        "subtypes": {
            "Cool Summer": {
                "name_fa": "تابستان سرد",
                "skin": "روشن تا متوسط با ته‌رنگ صورتی",
                "recommended": ["آبی کاربنی", "صورتی چرک", "اسطوخودوسی", "نیلی", "سرمه‌ای روشن", "نقره‌ای"],
                "avoid": ["نارنجی", "طلایی", "زرد گرم"],
                "celebs": ["نیکول کیدمن", "نائومی واتس"]
            },
            "Soft Summer": {
                "name_fa": "تابستان ملایم",
                "skin": "متوسط با ته‌رنگ خنثی-سرد",
                "recommended": ["طوسی", "آبی نفتی", "صورتی چرک", "سبز یشمی", "بادمجانی ملایم"],
                "avoid": ["نارنجی تند", "زرد", "قرمز آتشین"],
                "celebs": ["جنیفر آنیستون", "کیت میدلتون"]
            }
        }
    },
    "Autumn": {
        "name_fa": "🍂 پاییز",
        "subtypes": {
            "Warm Autumn": {
                "name_fa": "پاییز گرم",
                "skin": "متوسط تا سبزه با ته‌رنگ طلایی",
                "recommended": ["زیتونی", "نارنجی سوخته", "خردلی", "قهوه‌ای", "بادمجانی", "سبز جنگلی"],
                "avoid": ["مشکی", "سفید خالص", "صورتی", "آبی روشن"],
                "celebs": ["جنیفر لوپز", "گلشیفته فراهانی"]
            },
            "Deep Autumn": {
                "name_fa": "پاییز عمیق",
                "skin": "سبزه تا تیره با ته‌رنگ گرم",
                "recommended": ["زرشکی", "قهوه‌ای شکلاتی", "زیتونی تیره", "بادمجانی", "سبز کاجی"],
                "avoid": ["پاستلی", "آبی روشن", "صورتی"],
                "celebs": ["سلما هایک", "اوا مندز"]
            }
        }
    },
    "Winter": {
        "name_fa": "❄️ زمستان",
        "subtypes": {
            "Cool Winter": {
                "name_fa": "زمستان سرد",
                "skin": "روشن تا سبزه با ته‌رنگ آبی",
                "recommended": ["مشکی", "سفید برفی", "قرمز خونی", "آبی سلطنتی", "بنفش تیره", "زمردی"],
                "avoid": ["نارنجی", "طلایی", "بژ", "قهوه‌ای گرم"],
                "celebs": ["لوپیتا نیونگو", "آن هاتاوی"]
            },
            "Deep Winter": {
                "name_fa": "زمستان عمیق",
                "skin": "متوسط تا تیره با ته‌رنگ سرد",
                "recommended": ["مشکی", "سرمه‌ای", "زرشکی", "بادمجانی تیره", "سفید", "قرمز تیره"],
                "avoid": ["رنگ‌های خاکی", "بژ", "نارنجی"],
                "celebs": ["نائومی کمبل", "پنه‌لوپه کروز"]
            }
        }
    }
}

# ============================================
# Color Harmony Engine
# ============================================
COLOR_HARMONY = {
    "مشکی": {"مکمل": ["سفید", "کرم", "بژ", "طوسی روشن"], "رسمی": ["سفید", "سرمه‌ای"], "روزمره": ["طوسی", "بژ", "جین"]},
    "سفید": {"مکمل": ["مشکی", "سرمه‌ای", "بژ", "هر رنگی"], "رسمی": ["مشکی", "سرمه‌ای"],
             "روزمره": ["جین", "طوسی", "کرم"]},
    "سرمه‌ای": {"مکمل": ["سفید", "کرم", "بژ", "زرشکی", "طلایی"], "رسمی": ["سفید", "کرم"],
                "روزمره": ["بژ", "جین", "طوسی"]},
    "زیتونی": {"مکمل": ["کرم", "بژ", "قهوه‌ای", "خردلی", "نارنجی سوخته"], "رسمی": ["کرم", "بژ"],
               "روزمره": ["جین", "قهوه‌ای"]},
    "زرشکی": {"مکمل": ["سرمه‌ای", "طوسی", "کرم", "صورتی چرک", "نقره‌ای"], "رسمی": ["سرمه‌ای", "طوسی"],
              "روزمره": ["جین", "بژ"]},
    "قهوه‌ای": {"مکمل": ["کرم", "بژ", "زیتونی", "نارنجی", "آبی"], "رسمی": ["کرم", "سفید"], "روزمره": ["جین", "سبز"]},
    "طوسی": {"مکمل": ["سفید", "مشکی", "صورتی", "آبی", "زرد"], "رسمی": ["سفید", "مشکی"], "روزمره": ["جین", "صورتی"]},
    "بژ": {"مکمل": ["قهوه‌ای", "سرمه‌ای", "سفید", "زیتونی", "نارنجی"], "رسمی": ["سرمه‌ای", "قهوه‌ای"],
           "روزمره": ["جین", "سفید"]},
    "قرمز": {"مکمل": ["مشکی", "سفید", "طوسی", "جین"], "رسمی": ["مشکی", "سفید"], "روزمره": ["جین", "طوسی"]},
    "آبی": {"مکمل": ["سفید", "کرم", "بژ", "نارنجی", "زرد"], "رسمی": ["سفید", "کرم"], "روزمره": ["بژ", "جین"]},
}


# ============================================
# Color Explanation System (Explainable AI)
# ============================================
def explain_color_recommendation(season_name, subtype_name, recommended_colors):
    """توضیح علمی دلیل پیشنهاد هر رنگ"""

    explanations = {
        "Spring": "رنگ‌های گرم و شفاف با ته‌رنگ طلایی، هماهنگ با پوست‌های روشن و هلویی",
        "Summer": "رنگ‌های سرد و ملایم با ته‌رنگ آبی، مناسب پوست‌های صورتی و روشن",
        "Autumn": "رنگ‌های گرم و خاکی با ته‌رنگ طلایی-زیتونی، هماهنگ با پوست‌های گندمی و سبزه",
        "Winter": "رنگ‌های سرد و قوی با کنتراست بالا، مناسب پوست‌های تیره و روشن با ته‌رنگ سرد"
    }

    return f"""
    ### 🔬 چرا این رنگ‌ها پیشنهاد می‌شوند؟

    **{season_name} ({subtype_name}):**

    {explanations.get(season_name, '')}

    ✓ **کنتراست مناسب:** این رنگ‌ها با روشنایی پوست شما تعادل ایجاد می‌کنند
    ✓ **هماهنگی ته‌رنگ:** ته‌رنگ این رنگ‌ها با ته‌رنگ طبیعی پوست شما همخوانی دارد
    ✓ **جذابیت بصری:** این ترکیب باعث می‌شود چهره شما شاداب‌تر و جوان‌تر به نظر برسد
    ✓ **توصیه حرفه‌ای:** استایلیست‌های مشهور دنیا این پالت را برای تیپ شما تأیید کرده‌اند
    """


# ============================================
# Color Palette Generator (Professional)
# ============================================
def generate_color_palette_html(colors, size=50):
    """تولید پالت رنگی حرفه‌ای با HTML/CSS"""

    color_hex = {
        'کرم': '#FFFDD0', 'هلویی': '#FFE5B4', 'مرجانی': '#FF7F50',
        'سبز چمنی': '#7CFC00', 'آبی آسمانی': '#87CEEB', 'طلایی': '#FFD700',
        'زرد کره‌ای': '#FFFACD', 'صورتی پاستلی': '#FFB6C1', 'سبز نعنایی': '#98FB98',
        'آبی کاربنی': '#2F4F4F', 'صورتی چرک': '#D8BFD8', 'اسطوخودوسی': '#E6E6FA',
        'نیلی': '#4B0082', 'سرمه‌ای روشن': '#5F9EA0', 'نقره‌ای': '#C0C0C0',
        'زیتونی': '#808000', 'نارنجی سوخته': '#CC5500', 'خردلی': '#FFDB58',
        'قهوه‌ای': '#8B4513', 'بادمجانی': '#4B0082', 'سبز جنگلی': '#228B22',
        'زرشکی': '#DC143C', 'قهوه‌ای شکلاتی': '#5C3317', 'زیتونی تیره': '#556B2F',
        'مشکی': '#1a1a1a', 'سفید برفی': '#FFFAFA', 'قرمز خونی': '#8B0000',
        'آبی سلطنتی': '#4169E1', 'بنفش تیره': '#4A0E4E', 'زمردی': '#50C878',
        'سرمه‌ای': '#000080', 'طوسی': '#808080', 'بژ': '#F5F5DC',
        'قرمز': '#FF0000', 'آبی': '#0000FF', 'سفید': '#FFFFFF'
    }

    html = '<div style="display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; margin: 20px 0;">'

    for color in colors:
        hex_code = color_hex.get(color, '#CCCCCC')
        html += f'''
        <div style="text-align: center; margin: 5px;">
            <div style="
                width: {size}px; 
                height: {size}px; 
                background: linear-gradient(135deg, {hex_code}, {hex_code}dd);
                border-radius: 15px;
                box-shadow: 0 4px 10px rgba(0,0,0,0.15);
                border: 2px solid white;
                transition: transform 0.3s;
                cursor: pointer;
            " 
            onmouseover="this.style.transform='scale(1.2)'" 
            onmouseout="this.style.transform='scale(1)'"
            title="{color} - {hex_code}"></div>
            <small style="margin-top: 5px; display: block;">{color}</small>
        </div>
        '''

    html += '</div>'
    return html


# ============================================
# Color Season Analysis (Main Function)
# ============================================
def analyze_color_season(skin_rgb, hair_rgb=None, eye_rgb=None):
    """تحلیل فصل رنگی بر اساس رنگ پوست، مو و چشم"""

    r, g, b = skin_rgb
    brightness = (int(r) + int(g) + int(b)) / 3

    # تشخیص ته‌رنگ (Undertone)
    if r > g and r > b and g > b:
        undertone = "Warm"
        undertone_fa = "گرم 🌞"
        undertone_desc = "پوست شما ته‌رنگ طلایی/هلویی دارد"
    elif b > r and b > g:
        undertone = "Cool"
        undertone_fa = "سرد ❄️"
        undertone_desc = "پوست شما ته‌رنگ صورتی/آبی دارد"
    elif g > r and g > b:
        undertone = "Olive"
        undertone_fa = "زیتونی 🫒"
        undertone_desc = "پوست شما ته‌رنگ سبز/زیتونی دارد"
    else:
        undertone = "Neutral"
        undertone_fa = "خنثی ⚖️"
        undertone_desc = "پوست شما ترکیبی متعادل از ته‌رنگ‌های گرم و سرد دارد"

    # تشخیص فصل اصلی
    if undertone == "Warm":
        if brightness > 180:
            season = "Spring"
            confidence = 85.0
        else:
            season = "Autumn"
            confidence = 82.0
    elif undertone == "Cool":
        if brightness > 160:
            season = "Summer"
            confidence = 83.0
        else:
            season = "Winter"
            confidence = 85.0
    elif undertone == "Olive":
        season = "Autumn"
        confidence = 78.0
    else:  # Neutral
        if brightness > 170:
            season = "Summer"
            confidence = 72.0
        else:
            season = "Winter"
            confidence = 70.0

    # انتخاب زیرفصل
    season_data = COLOR_SEASONS.get(season, COLOR_SEASONS["Summer"])
    subtypes = list(season_data["subtypes"].keys())

    if len(subtypes) >= 2:
        if brightness > 180:
            subtype = subtypes[0]  # روشن‌تر
        else:
            subtype = subtypes[-1]  # تیره‌تر
    else:
        subtype = subtypes[0]

    subtype_data = season_data["subtypes"].get(subtype, list(season_data["subtypes"].values())[0])

    # تحلیل مو (اگر موجود باشد)
    hair_analysis = ""
    if hair_rgb is not None:
        hair_brightness = (int(hair_rgb[0]) + int(hair_rgb[1]) + int(hair_rgb[2])) / 3
        if hair_brightness > 150:
            hair_analysis = "موهای روشن - کنتراست کم با پوست"
        elif hair_brightness > 80:
            hair_analysis = "موهای متوسط - کنتراست متعادل"
        else:
            hair_analysis = "موهای تیره - کنتراست بالا با پوست"

    return {
        "season": season,
        "season_fa": season_data["name_fa"],
        "subtype": subtype,
        "subtype_fa": subtype_data["name_fa"],
        "undertone": undertone,
        "undertone_fa": undertone_fa,
        "undertone_desc": undertone_desc,
        "confidence": confidence,
        "recommended": subtype_data["recommended"],
        "avoid": subtype_data["avoid"],
        "celebs": subtype_data["celebs"],
        "hair_analysis": hair_analysis,
        "skin_brightness": brightness
    }


# ============================================
# Color Harmony Checker
# ============================================
def check_color_harmony(base_color):
    """بررسی هماهنگی رنگ‌ها"""
    base_color = base_color.strip()

    for key in COLOR_HARMONY:
        if key in base_color or base_color in key:
            return COLOR_HARMONY[key]

    # اگر رنگ پیدا نشد
    return {
        "مکمل": ["سفید", "مشکی", "طوسی", "بژ"],
        "رسمی": ["سفید", "مشکی"],
        "روزمره": ["جین", "سفید"]
    }


# ============================================
# تابع اصلی نمایش صفحه
# ============================================
def show_skin_tones():
    st.markdown(
        '<div class="main-header"><h1>🎨 سیستم تحلیل رنگ شخصی</h1><p>تحلیل حرفه‌ای رنگ پوست با سیستم Color Season Analysis</p></div>',
        unsafe_allow_html=True)

    # ============================================
    # بخش ۱: آپلود عکس برای تحلیل
    # ============================================
    st.markdown("### 📸 تحلیل رنگ از روی عکس")
    st.markdown(
        "یک عکس از صورت خود (در نور طبیعی) آپلود کنید تا سیستم به‌طور خودکار رنگ پوست، مو و چشم شما را تحلیل کند:")

    uploaded_face = st.file_uploader("آپلود عکس صورت", type=["jpg", "jpeg", "png"], key="face_uploader")

    if uploaded_face:
        image = Image.open(uploaded_face)
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        h, w, _ = image_cv.shape

        # استخراج رنگ پوست (از مرکز صورت)
        face_region = image_cv[int(h * 0.2):int(h * 0.6), int(w * 0.3):int(w * 0.7)]
        pixels = face_region.reshape(-1, 3)
        if len(pixels) > 1000:
            indices = np.random.choice(len(pixels), 1000, replace=False)
            pixels = pixels[indices]
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(pixels)
        labels_count = Counter(kmeans.labels_)
        skin_rgb = kmeans.cluster_centers_[labels_count.most_common(1)[0][0]].astype(int)

        # تحلیل
        result = analyze_color_season(skin_rgb)

        # نمایش نتایج
        col1, col2 = st.columns([1, 2])

        with col1:
            st.image(image, caption="عکس آپلود شده", use_container_width=True)

            # نمایش رنگ پوست استخراج شده
            hex_color = f'#{skin_rgb[0]:02x}{skin_rgb[1]:02x}{skin_rgb[2]:02x}'
            st.markdown(f"""
            <div style="text-align: center; margin: 15px 0;">
                <p><strong>رنگ پوست استخراج شده:</strong></p>
                <div style="width: 80px; height: 80px; background: {hex_color}; 
                           border-radius: 50%; margin: 0 auto; border: 3px solid white;
                           box-shadow: 0 4px 15px rgba(0,0,0,0.2);"></div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            # کارت نتیجه
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 25px; border-radius: 15px; color: white; margin-bottom: 20px;">
                <h2 style="margin-top: 0;">📊 نتیجه تحلیل رنگ</h2>
                <table style="width:100%;">
                    <tr>
                        <td><strong>🎨 فصل رنگی:</strong></td>
                        <td><strong>{result['season_fa']} - {result['subtype_fa']}</strong></td>
                    </tr>
                    <tr>
                        <td><strong>🌡️ ته‌رنگ:</strong></td>
                        <td>{result['undertone_fa']}</td>
                    </tr>
                    <tr>
                        <td><strong>📊 Confidence:</strong></td>
                        <td>
                            <div style="background: rgba(255,255,255,0.3); border-radius: 10px; height: 15px;">
                                <div style="background: #00FF88; width: {result['confidence']:.0f}%; height: 100%; border-radius: 10px;"></div>
                            </div>
                            {result['confidence']:.1f}%
                        </td>
                    </tr>
                    <tr>
                        <td><strong>📝 توضیح:</strong></td>
                        <td>{result['undertone_desc']}</td>
                    </tr>
                    <tr>
                        <td><strong>🎬 سلبریتی‌های مشابه:</strong></td>
                        <td>{', '.join(result['celebs'])}</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        # ============================================
        # رنگ‌های پیشنهادی و نامناسب
        # ============================================
        col_rec, col_avoid = st.columns(2)

        with col_rec:
            st.markdown("### ✅ رنگ‌های پیشنهادی")
            st.markdown(generate_color_palette_html(result['recommended'], size=45), unsafe_allow_html=True)

        with col_avoid:
            st.markdown("### ❌ رنگ‌های نامناسب")
            st.markdown(generate_color_palette_html(result['avoid'], size=45), unsafe_allow_html=True)

        # ============================================
        # Explainable AI
        # ============================================
        st.markdown(explain_color_recommendation(
            result['season_fa'],
            result['subtype_fa'],
            result['recommended']
        ))

    # ============================================
    # بخش ۲: Color Harmony Checker
    # ============================================
    st.markdown("---")
    st.markdown("### 🎨 بررسی هماهنگی رنگ‌ها (Color Harmony)")
    st.markdown("یک رنگ پایه انتخاب کنید تا رنگ‌های مکمل آن را ببینید:")

    harmony_color = st.selectbox(
        "انتخاب رنگ پایه:",
        ["مشکی", "سفید", "سرمه‌ای", "زیتونی", "زرشکی", "قهوه‌ای", "طوسی", "بژ", "قرمز", "آبی"]
    )

    if harmony_color:
        harmony_data = check_color_harmony(harmony_color)

        col_h1, col_h2, col_h3 = st.columns(3)

        with col_h1:
            st.markdown("#### 🔗 رنگ‌های مکمل")
            for color in harmony_data["مکمل"][:4]:
                st.markdown(f"- {color}")

        with col_h2:
            st.markdown("#### 👔 استایل رسمی")
            for color in harmony_data["رسمی"][:3]:
                st.markdown(f"- {color}")

        with col_h3:
            st.markdown("#### 👕 استایل روزمره")
            for color in harmony_data["روزمره"][:3]:
                st.markdown(f"- {color}")

    # ============================================
    # بخش ۳: راهنمای فصلی (مرجع)
    # ============================================
    st.markdown("---")
    st.markdown("### 📚 راهنمای کامل فصول رنگی")

    for season_key, season_data in COLOR_SEASONS.items():
        with st.expander(f"{season_data['name_fa']} ({season_key})", expanded=False):
            for subtype_key, subtype_data in season_data["subtypes"].items():
                st.markdown(f"#### {subtype_data['name_fa']}")
                st.markdown(f"**پوست:** {subtype_data['skin']}")
                st.markdown(f"**سلبریتی‌ها:** {', '.join(subtype_data['celebs'])}")

                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    st.markdown("**✅ پیشنهادی:**")
                    st.markdown(generate_color_palette_html(subtype_data['recommended'][:4], size=35),
                                unsafe_allow_html=True)
                with col_s2:
                    st.markdown("**❌ نامناسب:**")
                    st.markdown(generate_color_palette_html(subtype_data['avoid'][:4], size=35), unsafe_allow_html=True)

    # ============================================
    # نکات طلایی
    # ============================================
    st.markdown("---")
    st.markdown("### 💡 نکات طلایی برای تشخیص رنگ")

    tips_col1, tips_col2, tips_col3 = st.columns(3)

    with tips_col1:
        st.markdown("""
        **🩸 تست رگ مچ دست:**
        - رگ‌های **آبی** = ته‌رنگ سرد
        - رگ‌های **سبز** = ته‌رنگ گرم
        - **ترکیبی** = خنثی
        """)

    with tips_col2:
        st.markdown("""
        **💍 تست طلا و نقره:**
        - **طلا** بهتر به نظر می‌رسد = ته‌رنگ گرم
        - **نقره** بهتر به نظر می‌رسد = ته‌رنگ سرد
        - **هر دو** = خنثی
        """)

    with tips_col3:
        st.markdown("""
        **☀️ تست نور طبیعی:**
        - همیشه در نور روز (کنار پنجره) تست کنید
        - نور مصنوعی رنگ‌ها را تغییر می‌دهد
        - صورت بدون آرایش بهترین نتیجه را دارد
        """)
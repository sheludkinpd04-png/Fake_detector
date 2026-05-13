import streamlit as st
import pandas as pd
import json
import tempfile
import os
import matplotlib.pyplot as plt

from model import RuBertPredictor
from database import init_db, register_user, login_user, save_check, get_user_history
from database import get_all_users, get_all_history, delete_user

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

st.set_page_config(
    page_title="Проверка истинности новости | Detectify",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --pastel-blue: #E8F0FE;
        --pastel-green: #E8F5E9;
        --pastel-yellow: #FFF8E1;
        --pastel-red: #FFEBEE;
        --pastel-gray: #F5F5F5;
        --pastel-dark: #7A8B9E;
        --pastel-text: #5A6B7A;
        --pastel-text-dark: #4A5A6A;
        --white: #FFFFFF;
        --green-marker: #81C784;
        --yellow-marker: #FFD54F;
        --red-marker: #E57373;
    }
    
    .stApp {
        background-color: var(--white);
    }
    
    .main-header {
        text-align: center;
        padding: 16px 0 24px 0;
        margin-bottom: 32px;
    }
    .main-header h1 {
        font-size: 28px;
        font-weight: 400;
        color: var(--pastel-text-dark);
        margin: 0;
        letter-spacing: 1px;
    }
    
    .stTextArea textarea {
        background-color: var(--pastel-gray) !important;
        color: var(--pastel-text-dark) !important;
        border-radius: 16px !important;
        border: none !important;
        padding: 16px !important;
    }
    
    .char-counter {
        text-align: right;
        font-size: 12px;
        color: var(--pastel-dark);
        margin-top: 8px;
    }
    
    div.stButton > button {
        background-color: var(--pastel-gray) !important;
        color: var(--pastel-text-dark) !important;
        border: none;
        border-radius: 40px;
        padding: 10px 32px;
        font-size: 14px;
        font-weight: 400;
        cursor: pointer;
    }
    div.stButton > button:hover {
        background-color: #E0E0E0 !important;
    }
    
    /* Компактные кнопки в админ-панели */
    [data-testid="column"] .stButton {
        margin: 0;
        padding: 0;
    }
    [data-testid="column"] button {
        background-color: transparent !important;
        border: none !important;
        padding: 0 8px !important;
        margin: 0 !important;
        font-size: 14px !important;
        min-height: auto !important;
        line-height: 1 !important;
        box-shadow: none !important;
        color: #E57373 !important;
    }
    [data-testid="column"] button:hover {
        background-color: #FFEBEE !important;
        border-radius: 20px !important;
        color: #C62828 !important;
    }
    
    .result-percent {
        font-size: 64px;
        font-weight: 300;
        text-align: center;
        margin: 24px 0 12px 0;
    }
    .result-verdict {
        font-size: 16px;
        text-align: center;
        margin: 8px 0;
    }
    
    .info-panel {
        background-color: var(--pastel-gray);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .info-panel h4 {
        font-size: 16px;
        font-weight: 500;
        color: var(--pastel-text-dark);
        margin-top: 0;
        margin-bottom: 16px;
    }
    .info-panel p {
        font-size: 13px;
        color: var(--pastel-text);
        line-height: 1.5;
    }
    
    .interpretation-list {
        margin: 16px 0;
        padding-left: 20px;
    }
    .interpretation-list li {
        font-size: 13px;
        color: var(--pastel-text);
        margin: 10px 0;
    }
    
    .note {
        font-size: 11px;
        color: var(--pastel-dark);
        text-align: center;
        margin-top: 24px;
        padding-top: 16px;
        border-top: 1px solid #E8E8E8;
    }
    
    .stProgress > div > div {
        border-radius: 20px;
    }
    
    .stAlert {
        background-color: var(--pastel-gray) !important;
        border-radius: 16px !important;
        border: none !important;
    }
    
    .stSuccess {
        background-color: var(--pastel-green) !important;
        border: none !important;
    }
    
    .stInfo {
        background-color: var(--pastel-blue) !important;
        border: none !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: var(--pastel-gray);
    }
    [data-testid="stSidebar"] * {
        color: var(--pastel-text-dark);
    }
    [data-testid="stSidebar"] .stTextInput input {
        background-color: var(--white);
        border: none;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: var(--white);
        border-radius: 20px;
        padding: 6px 16px;
        font-size: 13px;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--pastel-blue) !important;
    }
    
    hr {
        margin: 32px 0;
        border-color: #F0F0F0;
    }
    
    .stExpander {
        background-color: var(--pastel-gray) !important;
        border-radius: 16px !important;
        border: none !important;
    }
    .stExpander summary {
        color: var(--pastel-text-dark) !important;
    }
    .stExpander .streamlit-expanderContent {
        background-color: var(--white) !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }
</style>
""", unsafe_allow_html=True)

init_db()

def extract_text_from_file(uploaded_file):
    if uploaded_file is None:
        return None
    
    file_extension = uploaded_file.name.split('.')[-1].lower()
    content = uploaded_file.read()
    
    if file_extension == 'txt':
        encodings = ['utf-8', 'cp1251', 'koi8-r', 'iso-8859-5', 'windows-1251']
        for encoding in encodings:
            try:
                text = content.decode(encoding)
                if '\ufffd' not in text:
                    return text.strip()
            except:
                continue
        return content.decode('utf-8', errors='ignore').strip()
    
    elif file_extension == 'csv':
        encodings = ['utf-8', 'cp1251', 'windows-1251']
        df = None
        for encoding in encodings:
            try:
                from io import StringIO
                decoded = content.decode(encoding)
                df = pd.read_csv(StringIO(decoded))
                break
            except:
                continue
        if df is None:
            return None
        text_columns = ['text', 'content', 'news', 'claim', 'statement', 'новость', 'текст']
        text_col = None
        for col in text_columns:
            if col in df.columns:
                text_col = col
                break
        if text_col:
            return ' '.join(df[text_col].astype(str).tolist())
        else:
            return ' '.join(df[df.columns[0]].astype(str).tolist())
    
    elif file_extension == 'json':
        encodings = ['utf-8', 'cp1251', 'windows-1251']
        data = None
        for encoding in encodings:
            try:
                decoded = content.decode(encoding)
                data = json.loads(decoded)
                break
            except:
                continue
        if data is None:
            return None
        if isinstance(data, list):
            texts = []
            for item in data:
                if isinstance(item, dict):
                    found = False
                    for key in ['text', 'claim', 'content', 'news', 'statement']:
                        if key in item and item[key]:
                            texts.append(str(item[key]))
                            found = True
                            break
                    if not found:
                        texts.append(str(item))
                else:
                    texts.append(str(item))
            return ' '.join(texts)
        elif isinstance(data, dict):
            for key in ['text', 'claim', 'content', 'news', 'statement']:
                if key in data and data[key]:
                    return str(data[key]).strip()
            return str(data).strip()
        else:
            return str(data).strip()
    
    elif file_extension == 'pdf':
        if not PDF_SUPPORT:
            st.warning("Для чтения PDF установите PyPDF2: pip install PyPDF2")
            return None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(content)
                tmp_path = tmp_file.name
            with open(tmp_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                text = ''
                for page in pdf_reader.pages:
                    text += page.extract_text() + ' '
            os.unlink(tmp_path)
            return text.strip() if text else None
        except Exception as e:
            st.error(f"Ошибка чтения PDF: {e}")
            return None
    
    else:
        st.warning(f"Неподдерживаемый формат: {file_extension}")
        return None


def display_result(probability):
    percent = probability * 100
    
    if probability >= 0.7:
        color = "#E57373"
        bg_color = "#FFEBEE"
        verdict = "Вероятно, фейковая новость"
    elif probability <= 0.3:
        color = "#81C784"
        bg_color = "#E8F5E9"
        verdict = "Вероятно, достоверная новость"
    else:
        color = "#FFD54F"
        bg_color = "#FFF8E1"
        verdict = "Спорный контент, требуется дополнительная проверка"
    
    st.markdown(f"""
    <div style="background-color: {bg_color}; border-radius: 24px; padding: 24px; margin: 20px 0;">
        <div class="result-percent" style="color: {color};">
            {percent:.0f}%
        </div>
        <div class="result-verdict" style="color: {color};">
            {verdict}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.progress(probability)


def display_info_panel():
    st.markdown("""
    <div class="info-panel">
        <h4>Как это работает</h4>
        <p>Система использует нейросетевую модель ruBERT, дообученную на датасете фактчекинга RuFacts. Приложение анализирует семантику и структуру текста, выдавая вероятность того, что сообщение является ложным.</p>
        <p>Приложение предназначено для анализа текстов объёмом до 5000 символов.</p>
    </div>
    
    <div class="info-panel">
        <h4>Интерпретация результатов</h4>
            <p><span style="color: #81C784;">●</span> <strong>0–30%</strong> — достоверно</p>
            <p><span style="color: #FFD54F;">●</span> <strong>30–70%</strong> — спорно</p>
            <p><span style="color: #E57373;">●</span> <strong>70–100%</strong> — фейк</p>
    </div>
    
    <div class="note">
        Результат является экспертным мнением ИИ и не является абсолютной истиной.
    </div>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        return RuBertPredictor(model_path="models/rubert_fake_detector_best.pth")
    except:
        st.warning("Модель не найдена, используется базовая версия")
        return RuBertPredictor()


if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = None
    st.session_state.is_admin = False

with st.sidebar:
    st.markdown("### Аккаунт")
    
    if not st.session_state.logged_in:
        tab1, tab2 = st.tabs(["Вход", "Регистрация"])
        
        with tab1:
            username = st.text_input("Логин", key="login_username")
            password = st.text_input("Пароль", type="password", key="login_password")
            if st.button("Войти", use_container_width=True):
                user_id, is_admin = login_user(username, password)
                if user_id:
                    st.session_state.logged_in = True
                    st.session_state.user_id = user_id
                    st.session_state.username = username
                    st.session_state.is_admin = is_admin
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль")
        
        with tab2:
            new_username = st.text_input("Логин", key="reg_username")
            new_password = st.text_input("Пароль", type="password", key="reg_password")
            confirm = st.text_input("Подтвердите пароль", type="password")
            if st.button("Зарегистрироваться", use_container_width=True):
                if new_password != confirm:
                    st.error("Пароли не совпадают")
                elif len(new_password) < 4:
                    st.error("Пароль минимум 4 символа")
                else:
                    user_id, success = register_user(new_username, new_password)
                    if success:
                        st.success("Регистрация успешна! Теперь войдите.")
                    else:
                        st.error("Пользователь уже существует")
    
    else:
        st.success(f"Вы вошли как {st.session_state.username}")
        
        if st.session_state.is_admin:
            st.markdown("---")
            st.markdown("### Админ-панель")
            
            admin_tab1, admin_tab2, admin_tab3 = st.tabs(["Пользователи", "Все проверки", "Статистика"])
            
            with admin_tab1:
                st.markdown("#### Управление пользователями")
                users = get_all_users()
                if users:
                    for user in users:
                        col1, col2, col3, col4 = st.columns([2, 1.5, 2, 0.5])
                        with col1:
                            st.write(f"**{user[1]}**")
                        with col2:
                            st.write("Админ" if user[2] else "Пользователь")
                        with col3:
                            st.write(user[3][:10] if user[3] else "")
                        with col4:
                            if user[1] != "admin":
                                if st.button("✖", key=f"del_{user[0]}", help="Удалить пользователя"):
                                    delete_user(user[0])
                                    st.rerun()
                else:
                    st.info("Нет пользователей")
            
            with admin_tab2:
                st.markdown("#### Все проверки")
                all_history = get_all_history(limit=100)
                if all_history:
                    data = []
                    for h in all_history:
                        data.append({
                            "Пользователь": h[1],
                            "Текст": h[2][:60] + "..." if len(h[2]) > 60 else h[2],
                            "Вероятность": f"{h[3]*100:.0f}%",
                            "Дата": h[4][:16] if h[4] else ""
                        })
                    st.dataframe(pd.DataFrame(data), use_container_width=True)
                else:
                    st.info("Нет проверок")
            
            with admin_tab3:
                st.markdown("#### Статистика")
                users = get_all_users()
                all_history = get_all_history(limit=1000)
                
                col_metric1, col_metric2 = st.columns(2)
                with col_metric1:
                    st.metric("Всего пользователей", len(users))
                with col_metric2:
                    st.metric("Всего проверок", len(all_history))
                
                if all_history:
                    fake = sum(1 for h in all_history if h[3] >= 0.7)
                    sports = sum(1 for h in all_history if 0.3 < h[3] < 0.7)
                    true = sum(1 for h in all_history if h[3] <= 0.3)
                    
                    col_chart, col_stats = st.columns([1, 1])
                    
                    with col_chart:
                        st.markdown("#### Распределение проверок")
                        
                        labels = ['Достоверно (0-30%)', 'Спорно (30-70%)', 'Фейк (70-100%)']
                        sizes = [true, sports, fake]
                        colors = ['#81C784', '#FFD54F', '#E57373']
                        
                        filtered_data = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
                        
                        if filtered_data:
                            labels_filtered, sizes_filtered, colors_filtered = zip(*filtered_data)
                            
                            fig, ax = plt.subplots(figsize=(6, 6), facecolor='none')
                            fig.patch.set_alpha(0)
                            ax.set_facecolor('none')
                            
                            wedges, texts, autotexts = ax.pie(
                                sizes_filtered,
                                colors=colors_filtered,
                                autopct=lambda pct: f'{pct:.1f}%',
                                startangle=90,
                                explode=(0.05,) * len(sizes_filtered) if len(sizes_filtered) > 1 else (0,),
                                textprops={'fontsize': 11}
                            )
                            
                            for autotext in autotexts:
                                autotext.set_color('white')
                                autotext.set_fontweight('bold')
                                autotext.set_fontsize(12)
                            
                            for text in texts:
                                text.set_color('#4A5A6A')
                            
                            ax.axis('equal')
                            
                            st.pyplot(fig)
                            plt.close(fig)
                        else:
                            st.info("Нет данных для отображения")
                    
                    with col_stats:
                        st.markdown("#### Числовые значения")
                        st.write(f"Достоверно (0-30%): {true}")
                        st.write(f"Спорно (30-70%): {sports}")
                        st.write(f"Фейк (70-100%): {fake}")
                    
                    with st.expander("Детальная статистика по пользователям"):
                        user_stats = {}
                        for h in all_history:
                            username = h[1]
                            if username not in user_stats:
                                user_stats[username] = {"total": 0, "fake": 0, "sports": 0, "true": 0}
                            user_stats[username]["total"] += 1
                            if h[3] >= 0.7:
                                user_stats[username]["fake"] += 1
                            elif h[3] <= 0.3:
                                user_stats[username]["true"] += 1
                            else:
                                user_stats[username]["sports"] += 1
                        
                        user_data = []
                        for username, stats in user_stats.items():
                            user_data.append({
                                "Пользователь": username,
                                "Всего проверок": stats["total"],
                                "Достоверно": stats["true"],
                                "Спорно": stats["sports"],
                                "Фейк": stats["fake"]
                            })
                        
                        if user_data:
                            st.dataframe(pd.DataFrame(user_data), use_container_width=True)
                else:
                    st.info("Нет данных для отображения статистики")
        
        st.markdown("---")
        if st.button("Выйти из аккаунта", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_id = None
            st.session_state.username = None
            st.session_state.is_admin = False
            st.rerun()


st.markdown('<div class="main-header"><h1>Проверка истинности новости</h1></div>', unsafe_allow_html=True)

if not st.session_state.logged_in:
    st.info("👈 Войдите или зарегистрируйтесь, чтобы начать проверку")
else:
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        tab_manual, tab_file = st.tabs(["Текстовый ввод", "Загрузить файл"])
        
        text_input = ""
        
        with tab_manual:
            text_input = st.text_area(
                "",
                height=200,
                placeholder="Вставьте или введите текст новости здесь...",
                label_visibility="collapsed"
            )
            char_count = len(text_input)
            st.markdown(f"<div class='char-counter'>{char_count}/5000</div>", unsafe_allow_html=True)
        
        with tab_file:
            uploaded_file = st.file_uploader(
                "Выберите файл",
                type=['txt', 'csv', 'json', 'pdf'],
                label_visibility="collapsed"
            )
            if uploaded_file is not None:
                with st.spinner("Извлечение текста..."):
                    extracted = extract_text_from_file(uploaded_file)
                    if extracted:
                        text_input = extracted
                        st.success(f"Текст извлечён. Длина: {len(text_input)} символов")
                        with st.expander("Превью текста"):
                            st.write(text_input[:500] + ("..." if len(text_input) > 500 else ""))
                    else:
                        st.error("Не удалось извлечь текст")
        
        if st.button("Проверить", use_container_width=False):
            if text_input and len(text_input.strip()) > 10:
                if len(text_input) > 5000:
                    st.warning("Текст превышает 5000 символов")
                else:
                    with st.spinner("Анализ..."):
                        predictor = load_model()
                        probability = predictor.predict(text_input)
                        display_result(probability)
                        save_check(st.session_state.user_id, text_input[:500], probability)
                        st.success("Результат сохранён в историю")
            elif text_input and len(text_input.strip()) < 10:
                st.warning("Введите текст длиннее 10 символов")
            else:
                st.warning("Введите текст или загрузите файл")
        
        st.markdown("---")
        st.markdown("#### История проверок")
        history = get_user_history(st.session_state.user_id)
        if history:
            data = []
            for h in history[:10]:
                data.append({
                    "Текст": h[1][:70] + "..." if len(h[1]) > 70 else h[1],
                    "Вероятность": f"{h[2]*100:.0f}%",
                    "Дата": h[3][:16] if h[3] else ""
                })
            st.dataframe(pd.DataFrame(data), use_container_width=True)
        else:
            st.info("История проверок пуста")
    
    with col_right:
        display_info_panel()
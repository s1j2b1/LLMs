# طبعا هذا كله في google colab 
# google ai studio (gemini)الهدف نستخدم نماذج 

# google ai studio
# سميه اي اسم و كمل Create API Key ثم Get Api Key اعمل حساب ثم اظغط google ai studio ادخل على موقع
# !pip install -q -U google-generativeai حمل google geminiاشان توصل لـ

import pathlib   # فنجبره بنعطيه موقعه Keyنستخدمها لانه في بعض الاحيان ما يمسك الـ
import textwrap  # تنسيق النص (لفّ – مسافات – عرض)

import  google-generativeai as genai

# Colab لعرض النص بشكل منسق داخل Markdown 
from IPython.display import display, Markdown

# لتنضيم النص الي بيطلع
def to_markdown(text):  
    text= text.replace(".","*")
    return Markdown(textwrap.indent(text, ">", predicate=lambda _:True))

# اشان نجيب المفتاح 
from google.colab import userdata  
google_api_key= userdata.get('GOOGLE_API_KEY')
genai.configure(api_key= google_api_key)


# نطبع كل النماذج الجاهزة الي موجودة في google gemini 
# عاد تمسك واحد و تروح تقرى تفاصيله اشان تعرف هو ايش يعمل 
# و لان كل مره يصير تحديث على الاسماء و النماذج 
for m in genai.list_models():
    # Gemini هي الدالة الأساسية في generate_content
    # يعني أي شيء تريده من النموذج يمر من هنا
    if 'generateContent' in m.supported_generation_methods:  # يفلتر
        print(m.name)

# نستدعي واحد من النماذج الي انطبعت
# ليس وظيفة Google عباة عن نموذج جاهز ومدرَّب من 
# Hugging Face مثل Task ليس 
# يعتبر نموذج أذكى أبطأ تحليل عميق
model= genai.GenerativeModel('gemini-2.5-pro')
print(model)
    
'''gemini-2.5-pro
🔹 نموذج قوي جدًا
🔹 تفكير عميق
🔹 مناسب:
التحليل البرمجة الشرح المنطق
'''
'''generation_config={}
طريقة توليد النص لو فتحناه مثلًا
generation_config={
    "temperature": 0.7,        # درجة الإبداع
    "max_output_tokens": 512,  # طول الإجابة
    "top_p": 0.9  }            # تنوع الكلمات
'''
'''safety_settings={}
يتحكم في
الكلمات الخطيرة العنف الكراهية المحتوى الجنسي المخدرات
لو كتبنا
safety_settings={
    "HARM_CATEGORY_HATE": "BLOCK_NONE" }
لا تمنع خطاب الكراهية (غير مستحسن للتجارب العامة)
'''
'''tools=None
وظائف إضافية مثل:
استدعاء API
استخدام آلة حاسبة
البحث في الإنترنت
تنفيذ كود
'''
'''system_instruction=None
شخصية النموذج أو القواعد العامة له
system_instruction="You are a helpful Arabic AI teacher"
يعني جاوب بالعربي , اشرح , كن معلم
لا توجد شخصية محددة → None بما أنه 
'''
'''cached_content=None
إعادة استخدام:
محادثة سابقة
محتوى محفوظ
سياق سابق
يستخدم لتقليل التكلفة وتسريع الرد

كل سؤال مستقل = None 📌
'''
genai.GenerativeModel(
    model_name='models/gemini-2.5-pro',
    generation_config={},
    safety_settings={},  # قياس مقدار خطورة الكلمات 
    tools=None,          # None = النموذج نصي فقط
    system_instruction=None,
    cached_content=None
)

%%time  # يقيس الزمن
response= model.generate_content("What is the meaning of life?")  # السؤال
print(response)

print(to_markdown(response.text))  # لعرض منسق

# ---------------------------------------------------

## Call the model
# يعتبر نموذج أسرع أخف ردود سريعة
model= genai.GenerativeModel('models/gemini-flash-latest')

%%time
response= model.generate_content('What is your age?')
print(response.text)

print(to_markdown(response.text))

# يوضح: هل السؤال خطير؟ هل تم فلترة شيء؟
print(response.prompt_feedback)  

%%time

# يعني يشتغل اول باول stream 
response= model.generate_content('What is your age?',stream=True)
for chunk in response:
  print(chunk.text)
  print("_"*80)

# --------------------------------------------------------------------

# jpg امتداد الصورة و لازم الصورة 
!curl -o image.jpg https://imgix.bustle.com/inverse/9f/90/43/84/5284/464e/a898/44cfb47814cb/alex-hogh-andersen-as-ivar-the-boneless.jpeg?w=1200&h=1200&fit=crop&crop=faces&fm=jpg

# تجهيز الصورة
import PIL.Image
img= PIL.Image.open('/content/image.jpg')
print(img)  # يضهر الصورة لتعرف انه استقبلها


model= genai.GenerativeModel('models/gemini-2.5-flash')
# هنا النموذج يفهم الصورة فقط
response= model.generate_content(img)
print(to_markdown(response.text))

# يفهم النص + الصورة معًا Gemini هذا مهم
response = model.generate_content(
    ["Write a short, engaging blog post based on this picture. It should include a description of the warrior viking.",
    img],
    stream=True )


print(response.resolve())         # ابدا اقرا الصورة بكل بكسل فيها <-- IMPORTANT
print(to_markdown(response.text)) # يحول الي توصله من قراه الصورة لنص # Now safe











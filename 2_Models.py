
""" LLMs هذا الكود يعلّمك 3 أشياء أساسية جدًا في عالم :
1️⃣ كيف تستخدم Hugging Face
2️⃣ كيف تختار نموذج جاهز حسب المهمة
3️⃣ كيف تطبق LLM بدون تدريب ولا تعقيد"""

# الهدف نتعلم كيف نجيب نماذج جاهزة
# Hugging FACE تحتوي على الكثير من النماذج من 
# use this model اكتب الشي الي تريدة في بحث الموقع و ظغط 

# google colab نحتاج مفتاح النموذج اشان كذا نستخدم
# تعني واجهة جاهزة تقوم بكل شيء عنك
# تنفيذ inference , تجهيز البيانات , tokenizer اختيار النموذج , تحميله , تحميل 
from transformers import pipeline      

# تصنيف نصوص --------------------------------------------------

# NEGATIVE or POSITIVE الهدف نصنف النص هل 
# تلقائيًا يختار نموذج مناسب Hugging Face 
# أنت ما اخترت اسم نموذج النظام اختار لك الافتراضي
llm = pipeline("text-classification")   # اسم النموذج التصنيف
text= "Mohammad is a good guy"          # النص المراد تصنيفه
output= llm(text)                       # عملية التصنيف
print(output[0]["label"])               # يطبع اول اجابة
print(output[0])                        # يطلع مع النسبة ["label"] بدون

# توليد نص---------------------------------------------------

# تشوف كل النماذج المدربة Task تروح تختار Hugging Face تدخل
# Pipeline Task الشي الي نكتبه هنا يسمى
pipe = pipeline("text-generation")      # الهدف يعطي معلومات عن موضوع
print(pipe.model.config._name_or_path)  # كيف أعرف وش النموذج الافتراضي

texts= "omar playing dead evil part2"   # النص المراد التوليد عنه

# token يأخذ النص يتوقع الكلمة التالية ثم التي بعدها إلى أن يصل 100
outputs= pipe(texts, max_length= 100)   # عملية التوليد
print(outputs[0]["generated_text"]) 

# تلخيص النص --------------------------------------------

""" مثال واقعي جدًا 🧠
pipeline("summarization") لو شغلت هذا اليوم
واحد غيرك شغله بعد شهر ممكن يحصل نموذج مختلف
هنا احنى نحدد النموذج
النتائج نفس النموذج دائمًا نفس الأداء نفس اللغة تحكم كامل

"""
# الهدف يعطي ملخص
pipe = pipeline("summarization", model="facebook/bart-large-cnn")

texts= """Omar was known to have developed a lifestyle of not sleeping more than
 three hours every night in order to worship Allah (subḥānahu wa taʿālā)
at the last third of the night and to then recite Qur’an until Fajr.
He had memorised the Qur’ān in its entirety and was known as a humble 
and deeply religious man. He was reported to have completed the recitation
of the Qur’ān in its entirety every seven days, irrespective of the trials and
tribulations he faced in his life. His wisdom and courage was one that
was evident in his life, and as such an example for people to learn and follow."""         # النص المراد تصنيفه

# clean_up_tokenization_spaces ينضف الفراغات
outputs= pipe(
    texts,
    max_length=90,                     # طول الملخص
    clean_up_tokenization_spaces=True  # ينظف الفراغات
) 

print(outputs[0]["summary_text"])      # طباعة الملخص







# Encoder -> content -> Atension -> Decoder السيكوينس تو سيكونس هي 
'''هو التحديث على السيكوينس تو سيكونس Transformrs
6 Encoder & 6 Decoder زادوا عليها 
الي بعده و قبل لا يدخل يمر علىEncoder يدخل على Encoder و كل 
Decoder و يعمل مرة ثانية هذا في self-ttention -> feed forward neural network  
self-ttention -> feed forward العملية الي تصير هنا
x تدخل الكلمة -> self-ttention -> z يخرج وزن الكلمه -> feed forward يدخل في
ثم من خلال الوزن يعطيها اهمية بالنسبة للكلمات الثانية'''

# AutoTokenizer لتقطيع النص و تحويل النص → أرقام
# AutoModelForCausalLM نموذج لغوي يولّد النص كلمة بعد كلمة
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name= "gpt2"  # اسم واحد من النماذج الجاهزة

# Subwords / Tokens لا يستخدم كلمات → يستخدم GPT-2
tokenizer= AutoTokenizer.from_pretrained(model_name)  # GPT-2 تحميل طريقة تقطيع 
print(555)
print(f"tokenizer\n{tokenizer('AutoTokenizer')}")

# يحمّل أوزان مدرّبة مسبقًا
model= AutoModelForCausalLM.from_pretrained(model_name)  # تحميل النموذج

# Prompt Engineering هنا تدخل عالم
# منك فقط نص ذكي Encoder / Decoder لا يحتاج LLMالـ 
prompt= "Explain transformers like I'm five:"  # السؤال

# Tokens تحويل النص إلى 
# return_tensors (الاجابة)نوع البيانات الي بيرجعها 
# PyTorch مبني على GPT-2 لأن PyTorch Tensor تعني "pt"
inputs= tokenizer(prompt, return_tensors= "pt")


# مو كلمات Tokens أقصى عدد max_length 
# نجمتين يعني استقبل اي نوع من المدخلات
# do_sample= True اعطيني عينة يدخل عنصر العشوائية الإجابة تصير طبيعية
# النموذج يعطي أكثر إجابة متوقعة فقط (ممل) False لو 
# top_p اقرب اجابة للصحة بنسبة 
outputs= model.generate(**inputs, max_length= 1000, do_sample= True, top_p=0.9)

# فك التشفير وطباعة النص
print(tokenizer.decode(outputs[0], skip_special_tokens= True))

"""
🔗 الربط العبقري بين هذا الكود والكود السابق (المهم جدًا)
LSTM Seq2Seq	        Transformer GPT
Encoder يدوي	            داخلي
Decoder يدوي            	داخلي
One-hot	                    Embeddings
state_h / state_c         Self-Attention
Loop حرف حرف	           generate()
تدريب يدوي	               Pretrained
"""



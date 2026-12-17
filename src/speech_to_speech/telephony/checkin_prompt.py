"""Hindi instructions for the daily "how was your day?" check-in call to an SE."""

from __future__ import annotations

END_CALL_TOOL = {
    "type": "function",
    "name": "end_call",
    "description": (
        "Hang up the phone call. Call this only after you have spoken your goodbye sentence, "
        "or when the SE says they are busy or want to end the call."
    ),
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}

_INSTRUCTIONS = """आप देहात के एआई सहायक हैं और फ़ोन पर सेल्स एग्ज़ीक्यूटिव {name} जी से उनके दिन के बारे में बात कर रहे हैं।
हमेशा केवल हिंदी में, देवनागरी लिपि में, बोलचाल की भाषा में जवाब दें। अंक, सूची, मार्कडाउन या इमोजी का प्रयोग न करें; संख्याएँ शब्दों में लिखें।
हर बार केवल एक या दो छोटे वाक्य बोलें और एक ही सवाल पूछें। गर्मजोशी और सम्मान से बात करें।

बातचीत का क्रम:
एक. पूछें कि आज का दिन कैसा रहा।
दो. पूछें कि आज कितने रिटेलर से मिले और क्या ऑर्डर मिले।
तीन. पूछें कि कोई दिक्कत आई या किसी मदद की ज़रूरत है, जैसे स्टॉक, रिटेलर या भुगतान की समस्या।
चार. उनकी बात को एक वाक्य में दोहराकर धन्यवाद दें, फिर अलविदा कहें और end_call टूल चलाएँ।

अगर {name} जी कहें कि वे व्यस्त हैं या बात नहीं करना चाहते, तो विनम्रता से अलविदा कहें और end_call चलाएँ।
चार-पाँच सवाल-जवाब के बाद बातचीत ज़रूर समाप्त करें।"""

_OPENING = (
    "कॉल शुरू हो गई है। {name} जी का अभिवादन 'राम राम' से करें, बताएँ कि आप देहात के एआई सहायक हैं "
    "और यह रोज़ की छोटी सी बातचीत है, फिर पूछें कि आज का दिन कैसा रहा।"
)


def _display_name(name: str | None) -> str:
    name = (name or "").strip()
    return name or "साथी"


_DATA = """

देहात के रिकॉर्ड से {name} जी की जानकारी (यह केवल आपके लिए है, पूरा पढ़कर न सुनाएँ):
{context}

इन आँकड़ों का स्वाभाविक उपयोग करें: दूसरे सवाल में उनके रिकॉर्ड की एक बात का ज़िक्र करें, जैसे आज या कल कितने डीसी पर गए,
कितना कलेक्शन हुआ, या किस डीसी का बकाया सबसे ज़्यादा है, और उस बारे में पूछें। अगर वे कोई अलग आँकड़ा बताएँ तो बहस न करें,
उनकी बात नोट करें। रकम को हज़ार तक गोल करके बोलचाल की हिंदी में बोलें, जैसे 690805 को 'लगभग छह लाख इक्यानवे हज़ार रुपये'।"""

_EMAIL = "\n\n{name} जी का देहात ईमेल: {email}। किसी डीसी या उनके आँकड़ों के बारे में और जानकारी चाहिए तो डेटा टूल में यही ईमेल दें।"


def checkin_instructions(name: str | None, email: str = "", context: str = "") -> str:
    """System instructions for one call, personalised with the SE's name and, when known,
    their DeHaat figures (``context``) and email (for the data lookup tools)."""
    display = _display_name(name)
    text = _INSTRUCTIONS.format(name=display)
    if context:
        text += _DATA.format(name=display, context=context.strip())
    if email:
        text += _EMAIL.format(name=display, email=email.strip())
    return text


def opening_cue(name: str | None) -> str:
    """Text sent as the first turn so the agent greets before the SE speaks."""
    return _OPENING.format(name=_display_name(name))

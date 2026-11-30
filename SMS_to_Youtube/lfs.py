"""每个 LF 只看一条短信：命中规则就投票，否则弃权。"""

ABSTAIN = -1  # 弃权
HAM = 0       # 正常短信
SPAM = 1      # 垃圾短信


def lf_prize(text):
    """出现奖品和领取动作，投 spam。"""
    text = text.lower()
    if "prize" in text and "claim" in text:
        return SPAM
    return ABSTAIN


def lf_free_offer(text):
    import re
    t = text.lower()
    if not re.search(r'\bfree\b|\bfreephone\b', t):
        return -1
    if re.search(r'\b(?:are|r)\s+(?:you|u)\s+free\b|\b(?:you|u)\s+free\b|\b(?:am|i\'m|im)\s+free\b|\bonce\s+free\b|\bwhen\s+free\b|\bfree\s+now\b', t, re.S):
        return -1
    if re.search(r'\bfreephone\b|\bcall\s+free\b|\bfree\s+on\s+0800\b|\bfree\s+(?:entry|mins?|minutes|texts?|line\s+rental|gift|voucher|ringtone|tone|msg|message)\b|\bfree\s+1st\s+week\b', t, re.S):
        return 1
    if re.search(r'\bfor\s+free\b', t) and re.search(r'\b(?:gift|voucher|ringtone|tone|entry|ticket|book|dvd|cd|phone|sim|game|download|offer|trial|membership|product|service)\b', t, re.S):
        return 1
    if re.search(r'\b(?:entry|claim|prize|voucher|ringtone|tone)\b', t, re.S) and re.search(r'\b(?:txt|text|send|call)\b.{0,40}\b(?:to|2)?\s*\d{4,6}\b|\b09\d{7,}\b|\b0871\d{6,}\b|\b0800\d{6,}\b', t, re.S):
        return 1
    return -1


def lf_stop(text):
    """出现发送 STOP 退订的指令，投 spam。"""
    text = text.lower()
    if "reply stop" in text or "text stop" in text or "txt stop" in text:
        return SPAM
    return ABSTAIN


def lf_short_reply(text):
    import re
    t = text.strip().lower()
    if len(t) > 50 or not t:
        return -1
    if re.search(r'https?://|www\.|@\w+|\b[\w-]+\.(?:com|co\.uk|net|org|biz|info)\b', t, re.S):
        return -1
    if re.search(r'\b(?:txt|text|send|reply)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b', t, re.S):
        return -1
    if re.search(r'\b(?:09\d{7,}|0871\d{6,})\b|\b(?:150p|rcvd|free\s*msg|freemsg)\b', t, re.S):
        return -1
    if re.search(r'\b(?:prize|win|winner|claim|voucher|ringtone|tone|download|subscription|unsubscribe|opt\s*out|stop2stop|wallpaper)\b', t, re.S):
        return -1
    if re.search(r'\bmsg\b', t, re.S):
        return -1
    if re.search(r'\b(?:ok|okay|yeah|yep|no|nope|dunno|anything|sure|fine|thanks|sorry|lol|haha|gud|lor|lei|la|k|guess|wait)\b', t, re.S):
        return 0
    return -1


def lf_family(text):
    """提到自己的家人，投 ham。"""
    text = text.lower()
    if "my mum" in text or "my dad" in text or "my brother" in text or "my sister" in text:
        return HAM
    return ABSTAIN


def lf_meeting(text):
    """个人见面或出行安排，投 ham。"""
    text = text.lower()
    if "see you" in text or "see u" in text or "on my way" in text:
        return HAM
    return ABSTAIN


# 列表顺序就是投票矩阵 L 的列顺序。


def lf_shortcode_txt(text):
    import re
    t = text.lower()
    if re.search(r'\b(?:txt|text|send)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b', t, re.S):
        return 1
    return -1

def lf_premium_call(text):
    import re
    t = text.lower()
    if re.search(r'\bcall\b.{0,35}\b(?:09\d{7,}|0871\d{6,})\b', t, re.S):
        return 1
    return -1

def lf_winner_award(text):
    import re
    t = text.lower()
    if re.search(r"\b(?:won't|wont|not\s+won|never\s+won)\b", t, re.S):
        if not re.search(r"\byou\s+have\s+won\b|\byou['’]ve\s+won\b|\bu\s+have\s+won\b|\blucky\s+winner\b|\byou\s+are\s+(?:a\s+)?winner\b|\bclaim\s+your\s+prize\b", t, re.S):
            return -1
    if re.search(
        r"\byou\s+have\s+won\b|\byou['’]ve\s+won\b|\bu\s+have\s+won\b"
        r"|\blucky\s+winner\b|\byou\s+are\s+(?:a\s+)?winner\b"
        r"|\bclaim\s+your\s+prize\b|\bguaranteed\s+(?:prize|draw)\b",
        t, re.S
    ):
        return 1
    if re.search(r"\bwon\s+(?:a\s+|the\s+)?(?:prize|cash|voucher|draw|claim|award)\b", t, re.S):
        return 1
    if re.search(r"\bwinner\b.{0,30}\b(?:prize|cash|voucher|draw|claim|award)\b", t, re.S):
        return 1
    if re.search(r"\bawarded\b.{0,40}\b(?:prize|cash|voucher|award)\b", t, re.S):
        return 1
    return -1

def lf_free_promo(text):
    import re
    t = text.lower()

    url = r'https?://|www\.|\b[\w-]+\.(?:com|co\.uk|net|org|biz|info)\b'
    shortcode = r'\b(?:txt|text|send|reply)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b'
    premium = r'\b(?:09\d{7,}|0871\d{6,})\b'
    subs = r'\b(?:subscription|unsubscribe|opt\s*out|stop2stop)\b'
    promo_words = r'\b(?:prize|win|winner|claim|voucher|ringtone|tone|wallpaper|custcare)\b'
    adult_chat = r'\b(?:chat\s+now|send\s+chat|find\s+a\s+partner|single\s*\?|babe|babes|xxx|adult|sex|porn)\b|\b18\b'
    free_phone = r'\bfreephone\b|\bcall\s+free\b|\bfree\s+on\s+0800\s*\d{6,}\b'
    strong_ctx = shortcode + '|' + premium + '|' + subs + '|' + promo_words + r'|' + free_phone + r'|\b0800\s*\d{6,}\b'
    business_job = r'\b(?:log\s*in|urn|payee|confirm|beware|fraud|do\s+not\s+share|interview|salary|freshers)\b'

    if re.search(business_job, t, re.S) and re.search(url, t, re.S):
        if not re.search(
            shortcode + '|' + premium + '|' + subs + '|' + promo_words + '|' + free_phone
            + r'|\b0800\s*\d{6,}\b|' + adult_chat + r'|\b(?:hot|new)\s+downloads?\b',
            t, re.S
        ):
            return -1

    if re.search(r'\b(?:babe|babes|xxx|adult)\b', t, re.S) and re.search(
        r'@\s*\S+\.\w{2,}\b|\b(?:video|videos|chat|chat\s+now|send\s+chat|find\s+a\s+partner)\b|'
        + shortcode + '|' + premium + '|' + subs + '|' + promo_words,
        t, re.S
    ):
        return 1
    if re.search(adult_chat, t, re.S) and re.search(strong_ctx, t, re.S):
        return 1
    if re.search(r'\b(?:hot|new)\s+downloads?\b', t, re.S) and re.search(
        r'\b(?:free|click\s*&\s*open|next\s+link|ur\s+fone)\b', t, re.S
    ):
        return 1
    if re.search(shortcode, t, re.S):
        return 1
    if re.search(premium, t, re.S):
        return 1
    if re.search(subs, t, re.S):
        return 1
    if re.search(promo_words, t, re.S):
        return 1
    if re.search(r'\bfree\s+on\s+0800\s*\d{6,}\b', t, re.S):
        return 1
    if re.search(r'\b0800\s*\d{6,}\b', t, re.S) and re.search(
        r'\b(?:call|free|update|upgrade|upd8)\b', t, re.S
    ):
        return 1
    if re.search(r'\b(?:had|have)\s+your\s+mobile\b.{0,80}\b(?:free|update|upgrade|upd8)\b', t, re.S):
        return 1
    if re.search(r'\b(?:latest|new)\s+(?:colour|color|camera)\s+mobiles?\b', t, re.S) and re.search(
        r'\b(?:free|update|upgrade|upd8|0800)\b', t, re.S
    ):
        return 1
    if re.search(r'\bfree\b', t, re.S) and re.search(
        r'\b(?:mobile|phone)\b', t, re.S
    ) and re.search(r'\b(?:upgrade|update|upd8)\b', t, re.S):
        return 1
    if re.search(
        r'\bfreephone\b|\bcall\s+free\b|\bfree\s+on\s+0800\s*\d{6,}\b'
        r'|\bfree\s+(?:entry|mins?|minutes|texts?|line\s+rental|gift|voucher|ringtone|tone|msg|message|1st\s+week)\b',
        t, re.S
    ):
        return 1
    if re.search(r'\bfor\s+free\b', t, re.S) and re.search(
        r'\b(?:gift|voucher|ringtone|tone|entry|ticket|book|dvd|cd|phone|sim|game|download|offer|trial|membership|product|service)\b',
        t, re.S
    ):
        return 1
    return -1

def lf_personal_chat(text):
    import re
    t = text.lower()

    if re.search(r'\b(?:babe|babes|xxx|adult)\b', t, re.S) and re.search(
        r'@\s*\S+\.\w{2,}\b|\b(?:video|videos|chat|chat\s+now|send\s+chat|find\s+a\s+partner)\b|'
        r'\b(?:txt|text|send|reply)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b|'
        r'\b(?:09\d{7,}|0871\d{6,})\b|'
        r'\b(?:subscription|unsubscribe|opt\s*out|stop2stop)\b|'
        r'\b(?:prize|win|winner|claim|voucher|ringtone|tone|wallpaper)\b',
        t, re.S
    ):
        return -1

    if re.search(
        r'https?://|www\.|@\w+|\b[\w-]+\.(?:com|co\.uk|net|org|biz|info)\b'
        r'|\b(?:txt|text|send|reply)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b'
        r'|\b(?:09\d{7,}|0871\d{6,})\b'
        r'|\b0800\s*\d{6,}\b'
        r'|\bcall\s+free\s+now\b|\bcall\s+free\b|\bfreephone\b'
        r'|\b(?:150p|rcvd|free\s*msg|freemsg)\b'
        r'|\b(?:chat\s+now|send\s+chat|find\s+a\s+partner|single\s*\?)\b'
        r'|\b(?:hot\s+downloads|click\s*&\s*open|video\s+handset|xxx|adult|sex|porn)\b|\b18\b'
        r'|\b(?:subscription|unsubscribe|opt\s*out|stop2stop|reply\s+stop|to\s+stop\s+receiving)\b'
        r'|\b(?:prize|win|winner|claim|voucher|ringtone?s?|tone|wallpaper|wap|line\s+rental)\b'
        r'|\bfree\s+(?:text|txt|msg|message)\b'
        r'|brought\s+to\s+you\s+by|customer\s+service\s+announcement',
        t, re.S
    ):
        return -1

    everyday_free = re.search(
        r"\b(?:are|r)\s+(?:you|u)\s+free\b|\b(?:you|u)\s+free\b"
        r"|\b(?:am|i['’]m|im)\s+free\b|\bonce\s+free\b|\bwhen\s+free\b"
        r"|\bfree\s+now\b|\bfree\s+to\s+(?:call|phone|talk|chat|meet|come)\b",
        t, re.S
    )
    promotion_free_now = re.search(
        r'\bcall\s+free\s+now\b'
        r'|\bfree\s+now\b.{0,30}\b(?:0800|on\s+0800|loan|offer|video\s+phone|text\s+messages?|promo(?:tion)?)\b'
        r'|\b(?:loan|offer|video\s+phone|text\s+messages?|promo(?:tion)?)\b.{0,30}\bfree\s+now\b'
        r'|\b0800\s*\d{6,}\b'
        r'|\bcall\s+free\b|\bfreephone\b',
        t, re.S
    )
    if everyday_free and promotion_free_now:
        return -1

    if not everyday_free:
        if re.search(
            r'\b0800\s*\d{6,}\b'
            r'|\b(?:09\d{7,}|0871\d{6,})\b'
            r'|\b(?:txt|text|send|reply)\b.{0,40}\b(?:to|2)\s+\d{4,6}\b'
            r'|\bfree(?:fone)?\b.{0,60}\b(?:phone|mobile|upgrade|update|upd8|minutes|texts?|line\s+rental|delivery|0800|loan)\b'
            r'|\b(?:phone|mobile|upgrade|update|upd8|minutes|texts?|line\s+rental|delivery|loan)\b.{0,60}\bfree(?:fone)?\b'
            r'|\bloan\s+for\s+any\s+purpose\b'
            r'|\bcall\s+free\b|\bfreephone\b'
            r'|\bfor\s+free\b.{0,60}\b(?:phone|mobile|product|service|gift|voucher|ringtone|tone|entry|ticket|book|dvd|cd|sim|game|download|offer|trial|membership)\b'
            r'|\b(?:latest|new)\s+(?:colour|color|camera)\s+mobiles?\b'
            r'|\bmobile\s+(?:upd8|update|upgrade)\b'
            r'|\btext\s+yes\b|\breply\s+or\s+call\b|\btext\s+back\b.{0,20}\bhelp\b'
            r'|\b(?:unsubscribe|opt\s*out|stop2stop|reply\s+stop|to\s+stop\s+receiving)\b'
            r'|\bfree\s+(?:text|txt|msg|message)\b'
            r'|\b(?:ringtone?s?|wallpaper|wap|line\s+rental)\b',
            t, re.S
        ):
            return -1

    personal = r"\b(?:i|i'm|i’m|im|you|u|we|my|me|ur|your|he|she|they|him|her|them|hi|hey|dear|ok|yeah|no|dunno|lol|haha|gud|sorry|thanks|thx|see\s+(?:you|u)|how\s+(?:are|r)\s+(?:you|u)|babe(?:s)?|tomorrow|tonight|later|weekend|saturday|monday|meet|come|going|come\s+over|come\s+by|swing\s+by|pick\s+up|party|mum|mom|dad|mother|father|sister|brother|wife|husband|parents|family|how\s+far|anyways|exactly|guess|think|want|need|eat|food|school|work|home)\b"
    if re.search(personal, t, re.S):
        return 0
    return -1

LFS = [lf_prize, lf_free_offer, lf_stop, lf_short_reply, lf_family, lf_meeting, lf_shortcode_txt, lf_premium_call, lf_winner_award, lf_free_promo, lf_personal_chat]

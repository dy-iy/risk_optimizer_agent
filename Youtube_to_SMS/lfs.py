"""六个 YouTube 评论冷启动 LF；只接收正文，未命中返回弃权。"""

ABSTAIN = -1
HAM = 0
SPAM = 1


def lf_self_promotion(text):
    """引导访问或订阅自己的频道、视频或页面。"""
    import re
    text = text.lower()
    if re.search(r"\b(?:check\s+out|visit|look\s+at|watch|subscribe\s+to|follow)\b.{0,60}\b(?:my|our)\b.{0,25}\b(?:channel|videos?|page|music|profile)\b", text):
        return SPAM
    if re.search(r"\b(?:subscribe|sub)\s+(?:to\s+)?(?:me|my\s+channel)\b", text):
        return SPAM
    return ABSTAIN


def lf_promotional_link(text):
    import re
    table = {0x3000: 0x20}
    for i in range(0x21, 0x7f):
        table[0xff01 + i - 0x21] = i
    text = text.translate(table).lower()
    youtube_link = r"(?:https?://)?(?:www\.)?(?:youtube\.com/(?:watch\?v=|shorts/)|youtu\.be/|(?:/|^)watch\?v=)"
    short_service = r"(?:bit\.ly|adf\.ly|goo\.gl|tinyurl\.com|linkbucks\.com|shorte\.st|ouo\.io|bc\.vc|cutt\.ly|is\.gd|t\.co)"
    short_with_path = r"(?<![\w.])(?:https?://)?(?:www\.)?" + short_service + r"\s*/?\s*[a-z0-9_-]{3,}"
    if re.search(short_with_path, text):
        return 1
    domain = r"(?:https?://|www\.|\b[\w-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b)"
    spaced = r"\b[a-z0-9-]{2,}\s+(?:com|net|org|info|biz)\b"
    path_promo = r"(?:https?://|www\.)[^\s]+/(?:usr|user|product|products|shop|store|item|listing|offer|deal|buy|sell|promo|affiliate|ref|invite|join)\b"
    if re.search(path_promo, text):
        return 1
    if not re.search(youtube_link + "|" + domain + "|" + spaced, text):
        return -1
    action = r"\b(?:check(?:\s+(?:this|it))?\s+out|visit|click|download|sign\s+up|subscribe|earn|free|make\s+(?:money|thousands|bucks|cash)|paid|survey|join|delete\s+(?:the\s+)?space|thousands|bucks|money|cash|prize|giveaway|link\s+in|buy|order|purchase|search\s+up|look\s+up|follow)\b"
    if re.search(action, text):
        return 1
    return -1


def lf_money_offer(text):
    """承诺赚钱、现金收益或奖品领取。"""
    import re
    text = text.lower()
    if re.search(r"\b(?:earn|make|get)\b.{0,35}(?:\bmoney\b|\bcash\b|[$£€]\s*\d)", text):
        return SPAM
    if re.search(r"\b(?:claim|win)\b.{0,30}\b(?:prize|gift\s+card|cash)\b", text):
        return SPAM
    return ABSTAIN


def lf_video_opinion(text):
    import re
    text = text.lower()
    if re.search(r"https?://|www\.|(?<![\w@])[a-z0-9][a-z0-9-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b", text):
        return ABSTAIN
    promo = r"\b(?:like\s+this\s+comment|thumbs?\s+up|thumb\s+this\s+comment|share\s+this|replay|subscrib(?:e|ed|ing)?|check\s+out|my\s+channel|my\s+cover|follow\s+me|earn|prize|giveaway|support\s+my|link\s+in)\b"
    if re.search(promo, text):
        return ABSTAIN
    if re.search(r"\b(?:please\s+)?(?:like|thumbs?\s+up)\s+(?:this|the|my)\s+(?:video|comment)\b", text):
        if not re.search(r"\b(?:i|we)\b.{0,20}\b(?:like|love)\b", text):
            return ABSTAIN
    opinion = r"\b(?:love|like|hate|great|amazing|beautiful|awesome|best|worst|boring|nice|cool|perfect|sad|weird|good|bad|hot|sexy|cute|underrated|catchy|meaningful)\b"
    subject = r"\b(?:song|music|video|voice|performance|dance|beat|lyrics|cover|artist|band|singer|shakira|she|he)\b"
    if re.search(opinion, text) and re.search(subject, text):
        return HAM
    if re.search(r"\b(?:i|we)\s+(?:really\s+|also\s+|just\s+)?(?:like|love|enjoy|adore)\s+(?:this|the|your|that)\s+(?:song|music|video|voice|performance|dance|beat|lyrics|cover|artist|band|singer)\b", text):
        return HAM
    if re.search(subject + r".{0,30}\b(?:is|was|sounds?|looks?)\b.{0,20}" + opinion, text):
        return HAM
    if re.search(opinion + r".{0,30}" + subject, text):
        return HAM
    return ABSTAIN


def lf_view_discussion(text):
    import re
    text = text.lower()
    if re.search(r"https?://|www\.|\b[\w-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b", text):
        return -1
    if re.search(r"\b(?:subscribe|suscribe|sub|my\s+(?:channel|page|account)|check\s+out|follow\s+me|earn|money|cash|prize|giveaway|link\s+in)\b", text):
        return -1
    metric = r"\b(?:views?|subscribers?|subs?|likes?)\b"
    number_unit = r"(?:\b\d{1,3}(?:[,\s]\d{3})+(?:\.\d+)?\s*\+?\s*(?:[mkb]|bi|bn|million|billion|thousand)?\b|\b\d+(?:[.,]\d+)?\s*(?:[mkb]|bi|bn|million|billion|thousand)\b|\b(?:one|1|a)\s+(?:million|billion|thousand)\b|\b\d{4,}\b)"
    milestone = r"(?:" + number_unit + r"|\b(?:reach(?:ed|ing)?|hit|hitting|how\s+many|most\s+(?:watched|viewed|subscribed|liked)|checking|check|count|watch(?:ing)?)\b)"
    if re.search(metric + r".{0,60}" + milestone, text) or re.search(milestone + r".{0,60}" + metric, text):
        return 0
    if re.search(r"\b(?:lets?|let's|make\s+it|help)\b.{0,60}\b(?:reach|hit|get)\b.{0,30}\b(?:one|1|a)\s+(?:million|billion|thousand)\b", text):
        return 0
    if re.search(r"\bmost\s+(?:watched|viewed|subscribed|liked)\b.{0,40}\b(?:video|channel|song|music|content)\b", text) or re.search(r"\b(?:video|channel)\b.{0,40}\bmost\s+(?:watched|viewed|subscribed|liked)\b", text):
        return 0
    return -1


def lf_personal_reaction(text):
    import re
    text = text.lower()
    if re.search(r"https?://|www\.|(?<![\w@])[a-z0-9][a-z0-9-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b", text):
        return ABSTAIN
    if re.search(r"\b(?:subscrib(?:e|ed|ing)?|check\s+out|my\s+(?:channel|chanel|page|account|cover)|follow\s+me|money|prize|giveaway|thumb\s+this\s+comment|please\s+listen\s+my|link\s+in|buy|price|purchase)\b", text):
        return ABSTAIN
    words = re.findall(r"[a-z0-9']+", text)
    if len(words) <= 8 and re.search(r"\b(?:years?|yrs?)\s+(?:ago|soon|old)\b", text):
        return HAM
    if re.search(r"\b(?:i|we)\b.{0,50}\b(?:hear|heard|listen(?:ing)?|think\s+about|remember|felt\s+old|learned|used\s+to|grew\s+up|enjoy(?:ed)?|watching|watched|dancing|singing|found|came|clicked|decided|started)\b", text):
        return HAM
    if re.search(r"\bevery\s+time\s+(?:i|we)\s+(?:hear|heard|listen|watch|see)\b", text):
        return HAM
    if re.search(r"\b(?:this|the)\s+(?:song|music|video)\b.{0,40}\breminds?\s+me\b", text) or re.search(r"\breminds?\s+me\s+of\b", text):
        return HAM
    if re.search(r"\b(?:who(?:'s| is| else is| se)?|whose)\s+(?:is\s+)?watching\b", text):
        return HAM
    return ABSTAIN




def lf_check_out_content_promo(text):
    import re
    text = text.lower()
    text = re.sub(r"&#x?[0-9a-f]+;|&\w+;", " ", text)
    commercial = r"\b(?:my\s+(?:\w+\s+){0,2}(?:channel|page|account|video|music|cover)|subscrib(?:e|ed|ing)?\s+(?:to\s+)?my|buy|price|purchase|order|sale|shop|store|website|link\s+in|download|earn|money|prize|giveaway|(?:i|we)(?:'ve|'m|'re)?\s+(?:made|make|created|uploaded|produced))\b"
    external = r"https?://|www\.|(?<![\w@])[a-z0-9][a-z0-9-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b"
    strong_fan = r"\b(?:replay|views?|subscribers?|likes?|reach(?:ed|ing)?|stream(?:ing)?|watched|watching|fans?)\b"
    if re.search(strong_fan, text) and not re.search(commercial, text) and not re.search(external, text):
        return -1
    if re.search(r"\b(?:i|we)\s+(?:will|'ll|am\s+going\s+to|want\s+to|can'?t\s+wait\s+to)\s+(?:watch|check\s+out|look\s+up|search\s+up)\s+(?:this|the)\s+(?:video|song|music|channel)\b", text) and not re.search(commercial, text) and not re.search(external, text):
        return -1
    if re.search(r"\bgo\s+to\s+(?:da|the|this|my|our|his|her)?\s*(?:channel|page|profile|account|video|music|song)\b", text):
        return 1
    if re.search(r"\b(?:go(?:\s+in)?(?:\s+and)?\s+see|see|visit|check\s+out)\s+(?:my|our)\s+(?:channel|page|profile|account)\b", text) and re.search(r"\b(?:subscribe|suscribe|sub|follow)\b", text):
        return 1
    promo = r"\b(?:check\s+(?:this|it|that|our|my)\s+out|check\s+out|take\s+a\s+look\s+at|watch\s+this|search\s+up|look\s+up(?!\s+to)|come\s+and\s+check\s+out)\b"
    obj = r"\b(?:videos?|channels?|pages?|covers?|remix(?:es)?|mixtapes?|gameplay|clips?|artists?|bands?|songs?|music|dance|dancing|girl|boy|name|person|profile|account)\b"
    if re.search(promo + r".{0,80}" + obj, text) or re.search(obj + r".{0,80}" + promo, text):
        return 1
    words = re.findall(r"[a-z0-9']+", text)
    if re.match(r"^\s*(?:everyone\s+)?(?:come\s+and\s+)?(?:go\s+)?check\s+out\b", text) and len(words) <= 10:
        if not re.search(r"\b(?:my|our|me)\b", text) and not re.search(r"\b(?:this\s+video|watching|watched|replay|views?|stream(?:ing)?)\b", text):
            return 1
    return -1

def lf_social_follow_request(text):
    import re
    text = text.lower()
    target_inner = r"channel|chanel|page|pagee?|profile|account|youtube|facebook|instagram|twitter|tiktok|soundcloud|spotify|twitch|music|video|cover|content|recap"
    target = r"(?:" + target_inner + r")"
    target2 = r"(?:" + target_inner + r"|name)"
    if re.search(r"\b(?:don'?t|do\s+not|never)\s+(?:subscribe|suscribe|sub|follow)\b", text) and not re.search(r"don'?t\s+forget", text):
        return -1
    if re.search(r"\b(?:please|pleas|pls|plz|kindly)\s+(?:subscribe|suscribe|sub)\b", text):
        return 1
    if re.search(r"\b(?:subscribe|suscribe|sub)\s+(?:to\s+)?(?:my|our|me)\b.{0,50}\b" + target2 + r"\b", text):
        return 1
    if re.search(r"\b(?:subscribe|suscribe|sub)\s+(?:my|our)\s+" + target + r"\b", text):
        return 1
    if re.search(r"\b(?:my|our)\s+" + target + r"\b.{0,40}\b(?:and\s+)?(?:please\s+)?(?:subscribe|suscribe|sub|follow)\b", text):
        return 1
    if re.search(r"\b(?:go(?:\s+in)?(?:\s+and)?\s+see|see|visit|check\s+out|look\s+at)\s+(?:my|our)\s+" + target + r"\b", text) and re.search(r"\b(?:subscribe|suscribe|sub|follow)\b", text):
        return 1
    if re.search(r"\bfollow\s+(?:me|my|our)\b.{0,50}\b" + target + r"\b", text) or re.search(r"\bfollow\s+me\b", text):
        return 1
    if re.search(r"\bcheck\s+(?:my|me)\b.{0,50}\b(?:out|channel|chanel|page|profile|account|music|video|cover)\b", text):
        return 1
    if re.search(r"\bcheck(?:ing)?\s+me\s+out\b", text):
        return 1
    if re.search(r"\bsupport\s+(?:my|our|me)\b.{0,50}\b(?:channel|chanel|page|profile|account|music|video|cover)\b", text):
        return 1
    if re.search(r"\bstarted\s+(?:our|my)\s+(?:youtube\s+)?channel\b.{0,80}\b(?:show\s+support|support|subscribe|follow|check)\b", text):
        return 1
    if re.search(r"\blike\s+(?:this|my)\s+(?:pagee?|video|channel|profile|account)\b", text):
        if not re.search(r"\b(?:i|we)\b.{0,20}\blike\b", text):
            return 1
    if re.search(r"\bbecome\s+my\s+first\s+subscriber\b", text):
        return 1
    if re.search(r"\bthumb\s+(?:this|my)\s+comment\s+up\b|\bthumbs?\s+up\s+(?:this|my)\s+comment\b", text):
        return 1
    if re.search(r"\b(?:please|pleas|pls|plz|kindly)\s+listen\s+(?:to\s+)?my\b.{0,50}\b(?:cover|song|music|channel|account|video)\b", text):
        return 1
    if re.search(r"\blisten\s+(?:to\s+)?my\s+new\s+(?:cover|song|music|video)\b", text):
        return 1
    if re.search(r"\b(?:on|at)\s+my\s+(?:account|channel|profile|page)\b", text) and re.search(r"\b(?:please|pleas|pls|plz|listen|check|watch|subscribe|follow)\b", text):
        return 1
    if re.search(r"\b(?:thumbs?\s+up|like)\s+if\b.{0,60}\b(?:watch(?:ing)?|watched|see|seen|saw|read|listen(?:ing)?)\b", text):
        return 1
    if re.search(r"\b(?:subscribe|subscrib|sub|suscribe)\s+if\b.{0,60}\b(?:watch(?:ing)?|watched|see|seen|saw|read|listen(?:ing)?)\b", text):
        return 1
    if re.search(r"\blike\s+(?:and|&)\s+(?:subscribe|subscrib|sub|suscribe)\b", text):
        return 1
    if re.search(r"\blike\s+this\s+comment\b", text):
        if not re.search(r"\b(?:i|we)\b.{0,20}\blike\b", text):
            return 1
    return -1

def lf_price_product_listing(text):
    import re
    text = text.lower()
    price = r"(?:[$£€]\s*\d+(?:[.,]\d+)?|\bprice\s*[:=]?\s*\d+(?:[.,]\d+)?\b|\b\d+(?:[.,]\d+)?\s*(?:usd|dollars?|eur|gbp|pounds?)\b|\b\d+\s*(?:gb|tb)\b)"
    price_count = len(re.findall(price, text))
    domain = re.search(r"(?:https?://|www\.|\b[\w-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b)", text)
    sale = re.search(r"\b(?:price|purchase|buy|order|website|site|online|sale|shop|store|selling|sold)\b", text)
    strong = re.search(r"\b(?:visit\s+the\s+site|website\s+is|purchase\s+online|order\s+now|buy\s+now|click\s+here)\b", text)
    if strong and (domain or price_count >= 1):
        return SPAM
    if price_count >= 2 and sale:
        return SPAM
    if price_count >= 1 and domain and sale:
        return SPAM
    return ABSTAIN

def lf_youtube_link_promo(text):
    import re
    text = text.lower()
    link = r"(?:https?://)?(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/|(?:/|^)watch\?v=)"
    if not re.search(link, text):
        return ABSTAIN
    promo = r"\b(?:check\s+(?:(?:this|it)\s+)?out|watch|new\s+video|gameplay|come\s+and|go\s+to|please|subscribe)\b"
    if re.search(promo + r".{0,100}" + link, text) or re.search(link + r".{0,100}" + promo, text):
        return SPAM
    return ABSTAIN

def lf_affective_reaction_ham(text):
    import re
    text = text.lower()
    if re.search(r"https?://|www\.|(?<![\w@])[a-z0-9][a-z0-9-]+\.(?:com|net|org|info|biz|nl|co|io|ru|de|uk|fr|es|it|shop|store|xyz|online|me|tv)\b", text):
        return -1
    if re.search(r"\b(?:check\s+(?:this|it|out)|subscribe|suscribe|sub\s+me|follow|my\s+(?:channel|pagee?|video|music|profile|account)|visit|download|earn|make\s+money|prize|giveaway|buy|price|purchase|support\s+my|thumbs\s+up|like\s+this\s+comment|link\s+in|money|cash)\b", text):
        return -1
    if re.search(r"\b(?:love\s+(?:it|this|that|her|him|you|them)|i\s+(?:love|like|adore|miss|enjoy)\b)", text):
        return 0
    if re.search(r"\b(?:i|we)\b.{0,40}\b(?:love|adore|miss|enjoy)\b.{0,30}\b(?:this|the|your)\s+(?:song|music|video|voice|woman|girl|performance|dance|beat|lyrics|cover|artist|band|singer)\b", text):
        return 0
    if re.search(r"\b(?:makes?\s+me\s+(?:happy|smile|miss|remember|feel)|feel\s+(?:happy|good|great|alive|nostalgic))\b", text):
        return 0
    if re.search(r"\b(?:cool|nice|great|amazing|awesome|beautiful|perfect|best)\b.{0,25}\b(?:song|music|video|voice|performance|dance|beat|lyrics|cover|artist|band|singer)\b", text):
        return 0
    if re.search(r"\b(?:song|music|video|voice|performance|dance|beat|lyrics|cover|artist|band|singer)\b.{0,25}\b(?:is|was|looks?|sounds?)\b.{0,15}\b(?:perfect|great|amazing|awesome|beautiful|best|nice|cool|different)\b", text):
        return 0
    words = re.findall(r"[a-z0-9']+", text)
    if len(words) <= 4 and re.search(r"\b(?:wow+|woah+|omg+|omfg+|goo+d|good|love+|loved|like+|nice+|great+|amazing+|awesome+|beautiful+|perfect+|cool+)\b", text):
        return 0
    if len(words) <= 5 and re.search(r"\b(?:perfect|great|amazing|awesome|beautiful|best|nice|cool|different)\b", text):
        return 0
    if re.match(r"^\s*[\w' -]{1,40}\s+(?:is|was)\s+(?:perfect|great|amazing|awesome|beautiful|best|different|nice|cool)\s*[.!?]*\s*$", text):
        return 0
    if len(words) <= 6 and re.search(r"\bi\s*love\s+[a-z][a-z0-9'&-]{2,}\b", text):
        return 0
    if len(words) <= 5:
        stop = {"the", "this", "that", "and", "you", "for", "with", "is", "it", "to", "of", "a", "an", "i", "we", "me", "my", "our"}
        counts = {}
        for w in words:
            if len(w) >= 2 and w not in stop:
                counts[w] = counts.get(w, 0) + 1
        if any(v >= 2 for v in counts.values()):
            return 0
    return -1

LFS = [lf_self_promotion, lf_promotional_link, lf_money_offer, lf_video_opinion, lf_view_discussion, lf_personal_reaction, lf_check_out_content_promo, lf_social_follow_request, lf_price_product_listing, lf_youtube_link_promo, lf_affective_reaction_ham]

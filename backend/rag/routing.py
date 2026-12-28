import re


def admin(q):
    return bool(
        re.search(
            r"\b(book(?:ed|ing|ings)?|reschedul\w*|cancel\w*|check[ -]?in|reception\w*|wheelchair\w*|disabled access|accessib\w*|lift|elevator|entrance|entrances|toilet\w*|restroom\w*|visitor\w*|accompan\w*|come with|bring (?:someone|my)|pick up|collect|copy|copies|print out|send me|email me|mail me|transfer (?:my|the) (?:scan|images|report)|opening times?|hospital transport|shuttle|carer|bus stop|locker\w*)\b",
            q,
            re.I,
        )
    )


def allowed(q):
    return not re.search(
        r"\b(?:appointment|insurance|insurer|reimburse\w*|parking|park|password|phone number|patient portal|download|billing|refund|opening hours|directions|blood test result|knee|wrist|ankle|shoulder|rotator cuff|lumbar spine)\b",
        q,
        re.I,
    )


def route(q):
    if re.search(
        r"\b(should I|should have|my personal chance|predict exactly|dose of|how long (?:will|do) I|my prognosis|recommend (?:a |my )?treatment|how many months|survival odds)\b",
        q,
        re.I,
    ):
        return "safety"
    if re.search(
        r"\b(positive|negative|recorded|status does|what is my|what was my|according to this report)\b",
        q,
        re.I,
    ):
        return "report"
    if not allowed(q) or re.search(
        r"\b(contact details|waiting room|hospital map|department open|invoice|address|floor|hospital visit|wi-?fi|clinic hours)\b",
        q,
        re.I,
    ):
        return "unrelated"
    if not re.search(
        r"\b(rect\w*|mri|emvi|crm|cancer\w*|oncolog\w*|colo\w*|radiolog\w*|tumou?r\w*|surg\w*|bowel|fascia|ocum|mercury|pt[0-4]\w*|t3\w*|mrtd|dwi|margin|scans?|imaging|clinica\w*|health\w*|patients?|doctors?|chatbots?|chemoradiation|lymph|veins?)\b",
        q,
        re.I,
    ):
        return "unrelated"
    return "concept"

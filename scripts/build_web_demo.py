"""Build the sample document of the online demo and save its index and answers in public/demo.js.

    python scripts/build_web_demo.py https://your-deployment.vercel.app

The passages, vectors and answers all come from the deployed API, so the saved answers are real ones.
"""
import json, os, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCX = os.path.join(ROOT, "public", "sample_handbook.docx")
QUESTIONS = ["How many days per week can I work from home?", "How many vacation days do employees get?",
             "Сколько дней отпуска положено сотруднику?",
             "Tushlik tanaffusi soat nechada?", "What is the tyre pressure of a Boeing 747?"]


def make_sample(path):
    from docx import Document
    d = Document()
    d.core_properties.author, d.core_properties.title = "", "Acme Ltd employee handbook (sample)"
    d.add_heading("Acme Ltd employee handbook", 0)
    def section(title, *paras):
        d.add_heading(title, 1)
        for p in paras:
            d.add_paragraph(p)
    section("Remote work",
            "Employees may work remotely up to two days per week after completing their probation period. Remote days must be agreed with the team lead by Friday of the previous week, and the shared calendar must show them.",
            "The company reimburses home internet costs of up to 15 USD per month for remote employees. Send the receipt to the accounting team before the 25th of the month. Receipts sent later are paid with the next salary.",
            "Remote employees answer messages between 10:00 and 17:00 and join team meetings with their camera on.")
    d.add_heading("Equipment", 1)
    d.add_paragraph("Every employee receives a laptop on the first working day. Other items are ordered through the IT help desk and arrive within ten working days. The budgets below are the maximum price per item.")
    t = d.add_table(rows=1, cols=3); t.style = "Table Grid"
    for c, v in zip(t.rows[0].cells, ("Item", "Budget", "Replacement cycle")):
        c.text = v
    for row in [("Laptop", "1200 USD", "3 years"), ("Monitor", "250 USD", "4 years"), ("Headset", "60 USD", "2 years"),
                ("Office chair", "180 USD", "6 years")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    d.add_paragraph("Lost or stolen equipment must be reported to the IT help desk within 24 hours. When employees leave the company, they return all items on their last working day.")
    section("Отпуск",
            "Каждому сотруднику положено 28 календарных дней оплачиваемого ежегодного отпуска. Заявление на отпуск подаётся не позднее чем за две недели до его начала.",
            "Отпуск можно разделить на части, но одна из них должна длиться не менее 14 календарных дней. Неиспользованные дни переносятся на следующий год, но не более десяти дней.",
            "Отпуск без сохранения заработной платы согласуется с руководителем отдела и не может превышать 30 дней в год.")
    section("Ish vaqti",
            "Ish kuni soat 09:00 da boshlanadi va 18:00 da tugaydi. Tushlik tanaffusi 13:00 dan 14:00 gacha davom etadi.",
            "Kechikadigan xodim soat 09:30 gacha bo‘lim rahbariga xabar berishi kerak. Shanba va yakshanba dam olish kunlari hisoblanadi.",
            "Dam olish kunida ishlash faqat rahbarning yozma roziligi bilan mumkin. Bunday kun uchun ikki baravar haq to‘lanadi yoki boshqa dam olish kuni beriladi.")
    section("Business travel",
            "Trips are approved by the department head at least five working days before departure. The travel desk books flights and hotels, and employees do not pay for them in advance.",
            "The daily allowance is 40 USD inside Uzbekistan and 75 USD abroad. Taxi rides are paid back only when there is a receipt.",
            "A short trip report with all receipts is due within five working days after the return.")
    section("Sick leave",
            "An employee who is ill informs the team lead before 10:00 on the first day of absence. For absences longer than three days a medical certificate is required.",
            "Sick leave is paid in full for the first 14 days. After that, the rules of the state social insurance apply.")
    section("Information security",
            "Passwords must have at least 14 characters and are kept only in the company password manager. Two-step sign-in is required for email and for all systems with client data.",
            "Client documents may not be copied to personal devices or sent through personal messengers. Suspicious emails are forwarded to the security team, and links in them are not opened.")
    section("Training",
            "Each employee has a training budget of 500 USD per year for courses, books and conferences. The team lead approves the choice, and unused money is not carried over to the next year.",
            "English lessons are held in the office on Tuesdays and Thursdays at 18:15 and are free for all employees.")
    d.save(path)


def main(base):
    def call(path, data=None, kind="application/json"):
        body = data if isinstance(data, bytes) or data is None else json.dumps(data).encode()
        r = urllib.request.Request(base.rstrip("/") + "/api/" + path, body, {"content-type": kind} if body else {})
        with urllib.request.urlopen(r, timeout=120) as f:
            return json.load(f)
    with open(DOCX, "rb") as f:
        doc = call("parse?name=sample_handbook.docx", f.read(), "application/octet-stream")
    chunks = [{k: c[k] for k in ("id", "text", "heading", "file")} for c in doc["chunks"]]
    vectors = [v for i in range(0, len(chunks), 6) for v in call("embed", {"chunks": chunks[i:i + 6]})["vectors"]]
    answers = []
    for q in QUESTIONS:
        r = call("ask", {"question": q, "chunks": chunks, "vectors": vectors})
        print(f"\nQ: {q}\nA: {r['answer']}\n  ", [(s["rank"], chunks[s["id"]]["heading"], round(s["score"], 3), s["cited"]) for s in r["sources"]])
        if r["answer"]:
            answers.append({"question": q, **r})
            time.sleep(20)                       # stay inside the free per-minute quota
    with open(os.path.join(ROOT, "public", "demo.js"), "w", encoding="utf-8") as f:
        f.write("// Written by scripts/build_web_demo.py: the sample document, its index and real saved answers.\nwindow.DEMO="
                + json.dumps({"doc": doc, "vectors": vectors, "answers": answers}, ensure_ascii=False) + ";\n")
    print(f"\n{len(chunks)} passages, {len(answers)} saved answers")


if __name__ == "__main__":
    make_sample(DOCX)
    if len(sys.argv) > 1:
        main(sys.argv[1])

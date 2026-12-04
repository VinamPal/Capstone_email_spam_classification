import os
import pandas as pd
import numpy as np

def generate_email_dataset():
    """Generates a rich, diverse email spam dataset with ham and spam emails."""
    
    # 1. Realistic Ham (Legitimate) Emails
    ham_templates = [
        "Hi {name}, hope you are doing well. Let's discuss the quarterly roadmap meeting scheduled for tomorrow at 10 AM.",
        "Dear team, please find attached the updated project documentation and code review feedback.",
        "Hey {name}, are we still meeting for lunch today at 12:30? Let me know if you want to invite Sarah.",
        "Reminder: System maintenance will be performed this Saturday from 2:00 AM to 4:00 AM UTC.",
        "Your weekly summary report is ready. 14 tasks completed, 2 pending review.",
        "Hi {name}, can you please send over the latest financial statement for Q3? Thanks!",
        "Thanks for attending yesterday's presentation on machine learning pipelines. Here are the slides.",
        "Please confirm your availability for the client sprint review on Thursday afternoon.",
        "Hi {name}, I noticed a bug in line 45 of main.py. I opened a pull request to fix it.",
        "Good morning, here is the syllabus for the computer science course starting next Monday.",
        "Hey, did you get a chance to read the latest article on transformer architectures?",
        "Dear customer, your invoice #84920 has been processed successfully. Thank you for your business.",
        "Hi team, just a reminder that open enrollment for health benefits ends this Friday.",
        "Hello {name}, your package has been shipped and is estimated to arrive on Wednesday.",
        "Hi dad, just checking in to see how your trip to Chicago went. Talk soon!",
        "Meeting notes from today's sync: 1. Finalize UI designs. 2. Implement backend endpoints.",
        "Hi {name}, thanks for submitting your application for the Software Engineer role. We'll be in touch.",
        "Can you please review the attached draft agreement before we sign with the vendor?",
        "Hey, happy birthday! Hope you have a wonderful day celebrating with family and friends.",
        "The security patch has been deployed to staging. Please run regression testing."
    ]

    names = ["Alex", "John", "Sarah", "Emily", "David", "Michael", "Jessica", "Daniel", "Chris", "Amanda"]

    # 2. Realistic Spam Emails
    spam_templates = [
        "URGENT: Your bank account has been suspended due to suspicious activity. Click here to verify now!",
        "CONGRATULATIONS! You have been selected to win a free $1,000 Amazon Gift Card! Claim your reward immediately.",
        "Exclusive offer: Get up to 80% off brand name watches, electronics, and designer bags today only!",
        "Pre-approved loan up to $50,000 with 0% interest for 12 months! Apply online in just 2 minutes.",
        "Lose 10 pounds in 7 days with this secret miracle weight loss pill! Order now for 50% discount.",
        "FINAL NOTICE: You have 1 unclaimed inheritance payout of $2,500,000. Reply with your full details immediately.",
        "Earn $5,000 per week working from home with no prior experience required! Limited spots available.",
        "Hot singles in your area want to chat right now! Click here to create your free profile.",
        "Warning: Your cloud storage space is 99% full! Upgrade your account now to avoid losing files.",
        "Cryptocurrency boom! Multiply your Bitcoin investment by 10x in just 24 hours guaranteed!",
        "Dear winner, you won the International Email Lottery 2026. Send your bank details to claim cash reward.",
        "Refinance your mortgage rates as low as 1.9%! Save thousands of dollars every year.",
        "Cheap prescription medication available without doctor approval! Fast worldwide shipping.",
        "ALERT: Someone tried to login to your email from Russia. Click here to change password immediately.",
        "Make extra cash taking simple online surveys. Get paid instantly via PayPal or CashApp.",
        "Don't miss out! Buy cheap stock options before the big announcement tomorrow morning!",
        "Get a free trial of premium streaming services for 1 year! No credit card required.",
        "URGENT REQUEST: Wire transfer needed for business invoice payment today. Confidential deal.",
        "Instant credit score repair! Erase bad credit history in 30 days guaranteed.",
        "Limited time offer: Free luxury cruise vacation package for two! Click to redeem coupon."
    ]

    ham_extra = [
        "Hi, following up on our phone conversation regarding the database migration strategy.",
        "Please remember to update your timesheet for this week before end of day Friday.",
        "Attached is the agenda for the department town hall meeting next Tuesday.",
        "Hey, do you know what time the library closes on weekends?",
        "Your subscription renewal for Cloud Services has been confirmed for another year.",
        "Can we reschedule our 1-on-1 to 3 PM? I have a scheduling conflict.",
        "Great job on the product launch demo today! Everyone was very impressed.",
        "Here are the coordinates and directions for the team offsite location.",
        "Please let me know if you need access to the server logs for debugging.",
        "Hi {name}, I left the project folder on your desk. Let me know if you have questions.",
        "Reminder to submit your expense reports for the business trip by EOD.",
        "Hey, thanks for helping out with the deployment yesterday. Really appreciated it!",
        "The Python user group meetup is hosted at our office next Wednesday evening.",
        "Please check the updated design mockups in Figma and leave your comments.",
        "Your flight confirmation number for NYC is AB1234. Departure at 8:15 AM."
    ]

    spam_extra = [
        "WINNER ALERT: You won a brand new 65 inch 4K Smart TV! Click here to claim your prize.",
        "ACT NOW! Low rate personal loans available immediately despite bad credit score.",
        "Double your money in 3 days! Automated AI trading bot with 99.8% win rate.",
        "Secret formula to eliminate back pain permanently in 3 days! Watch free video presentation.",
        "Your Netflix subscription has expired! Update payment info now to restore service.",
        "Free casino spins! Deposit $10 and get $200 bonus chips instantly.",
        "Urgent Notice: Unclaimed tax refund of $1,420 pending approval. Verify identity now.",
        "Buy gold and silver before market crash! Free investor guide inside.",
        "Cheap online degree in 2 weeks! No classes or exams required.",
        "You have (1) unread security message from your PayPal administrator. Click link to read.",
        "Fast track loan approval in under 5 minutes without credit check!",
        "Discount pharmacy deal: 70% off all vitamins and dietary supplements.",
        "Congratulations customer! You've been chosen for an exclusive reward survey.",
        "Make $500 an hour testing websites from home! Sign up today.",
        "ALERT: Suspicious login attempt detected on your account. Secure your password immediately."
    ]

    records = []

    np.random.seed(42)
    for _ in range(350):
        tmpl = np.random.choice(ham_templates)
        name = np.random.choice(names)
        text = tmpl.format(name=name)
        if np.random.rand() > 0.5:
            text += f" Best regards, {np.random.choice(names)}."
        records.append({"text": text, "label": 0, "label_name": "ham"})

    for text in ham_extra * 10:
        name = np.random.choice(names)
        records.append({"text": text.format(name=name), "label": 0, "label_name": "ham"})

    for _ in range(350):
        tmpl = np.random.choice(spam_templates)
        text = tmpl
        if np.random.rand() > 0.5:
            text += " Call 1-800-555-0199 now!"
        records.append({"text": text, "label": 1, "label_name": "spam"})

    for text in spam_extra * 10:
        records.append({"text": text, "label": 1, "label_name": "spam"})

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    csv_path = os.path.join("c:\\Users\\a\\Desktop\\Machine Learning Suppervised email spam", "emails.csv")
    df.to_csv(csv_path, index=False)
    print(f"Generated {len(df)} emails (Ham: {sum(df['label']==0)}, Spam: {sum(df['label']==1)}) at {csv_path}")
    return df

if __name__ == "__main__":
    generate_email_dataset()

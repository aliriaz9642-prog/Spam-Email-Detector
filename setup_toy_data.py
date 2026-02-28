import os
from pathlib import Path

def setup_toy_data():
    """Create a sample SMSSpamCollection for testing."""
    data = [
        "ham\tHello, how are you today?",
        "ham\tI'm fine, thanks for asking.",
        "ham\tAre we still meeting for lunch at 12?",
        "ham\tCan you send me that report later?",
        "ham\tThe weather is nice today.",
        "ham\tI will be home by 6 PM.",
        "ham\tDon't forget to buy milk.",
        "ham\tYes, I'll see you there.",
        "ham\tIs the meeting still on?",
        "ham\tI'll call you in 5 minutes.",
        "ham\taliriaz.8442@gmail.com",
        "ham\tjohn.doe@example.com",
        "ham\tHi Ali, how represents the project status?",
        "ham\tMeeting at 3pm tomorrow.",
        "ham\tPlease find the attached file.",
        "ham\tThanks for the help!",
        "ham\tLet's catch up later.",
        "ham\tSee you soon.",
        "ham\tOk, sounds good.",
        "ham\tCall me when you're free.",
        "spam\tWIN A FREE PRIZE NOW! Click here: http://getrich.com",
        "spam\tUrgent! Your account has been suspended. Verify now.",
        "spam\tCongratulations! You won a $1000 gift card.",
        "spam\tGet cheap medication online. No prescription needed.",
        "spam\tEarn $5000 a week working from home! Join now.",
        "spam\tYou have a new inheritance waiting for you.",
        "spam\tClaim your free bonus now at our online casino.",
        "spam\tSpecial offer just for you! 90% discount on all items.",
        "spam\tExclusive deal: Buy 1 get 1 free. Act fast!",
        "spam\tYour loan has been approved. Wire money now.",
        "spam\tFREE MONEY FAST!!!",
        "spam\tViagra for cheap, buy now!",
        "spam\tClick here to claim your reward.",
        "spam\tYou have been selected for a special prize.",
        "spam\tAct now to save 50% on our latest deal."
    ]
    
    # Repeat data with uniqueness to avoid drop_duplicates
    full_data = []
    for i in range(30): 
        for entry in data:
            label, text = entry.split("\t")
            # For ham email addresses, we want them to stay mostly the same to be learned
            if "@" in text and "ham" in label:
                 full_data.append(f"{label}\t{text}")
            else:
                 full_data.append(f"{label}\t{text} (idx_{i}_{len(full_data)})")
    
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    data_path = raw_dir / "SMSSpamCollection"
    with open(data_path, "w", encoding="utf-8") as f:
        f.write("\n".join(full_data))
    
    print(f"Created toy dataset at {data_path}")

if __name__ == "__main__":
    setup_toy_data()

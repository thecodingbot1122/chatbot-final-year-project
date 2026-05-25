import pickle
import re
import random
import json
from data import products

# Load ML model and vectorizer
model = pickle.load(open("chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

with open("intents of chatbot.json") as f:
    intents = json.load(f)

cart = []
tracking_id = None

# Helper to clean user input exactly like the training data
def clean_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())

def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I didn't understand that."

def detect_product(user_input):
    for keyword in ["casual shoes", "sports shoes", "sandals", "formal shoes", "slippers"]:
        if keyword in user_input.lower(): return keyword
    return None

def detect_brand(user_input):
    for brand in ["nike","adidas","puma","reebok","bata","servis","hush puppies","woodland","levi's","superga"]:
        if brand in user_input.lower(): return brand
    return None

def detect_color(user_input):
    for color in ["black","white","blue","red","brown","grey","green","tan"]:
        if color in user_input.lower(): return color
    return None

def detect_price_condition(user_input):
    match = re.search(r"(under|above|less than|more than)\s*(\d+)", user_input.lower())
    if match:
        op = "under" if match.group(1) in ["under", "less than"] else "above"
        return {"operator": op, "value": int(match.group(2))}
    match = re.search(r"between\s*(\d+)\s*and\s*(\d+)", user_input.lower())
    if match:
        return {"operator":"between","min":int(match.group(1)),"max":int(match.group(2))}
    return None

def detect_stock(user_input):
    return "available" in user_input.lower() or "in stock" in user_input.lower()

def show_products(product_name=None, brand=None, color=None, price_condition=None, available_only=False):
    found = False
    print("\n🛒 Products Found:")
    print("-" * 60)
    for p in products:
        if product_name and product_name not in p["name"].lower(): continue
        if brand and brand.lower() != p.get("brand","").lower(): continue
        if color and color.lower() != p["color"].lower(): continue
        if available_only and p["stock"].lower() != "available": continue
        if price_condition:
            op = price_condition["operator"]
            if op == "under" and not (p["price"] < price_condition["value"]): continue
            if op == "above" and not (p["price"] > price_condition["value"]): continue
            if op == "between" and not (price_condition["min"] <= p["price"] <= price_condition["max"]): continue
        
        print(f"👟 {p['name'].title()} | Brand: {p.get('brand','N/A').title()} | Color: {p['color'].title()} | Price: Rs {p['price']} | {p['stock']}")
        found = True
        
    if not found:
        print("❌ Sorry, no product matched your exact search.")
    print("-" * 60, "\n")

def add_to_cart(user_input):
    product = detect_product(user_input)
    brand = detect_brand(user_input)
    color = detect_color(user_input)
    
    for p in products:
        if product and product not in p["name"].lower(): continue
        if brand and brand.lower() != p.get("brand","").lower(): continue
        if color and color.lower() != p["color"].lower(): continue
        
        cart.append(p)
        print(f"\n✅ Added to cart: {p['name'].title()} | Brand: {p.get('brand','N/A').title()} | Price: Rs {p['price']}\n")
        return
        
    print("\n❌ Please specify which product to add (e.g., 'add Nike casual shoes').\n")

def view_cart():
    if not cart:
        print("\n🛒 Your cart is empty.\n")
        return
    total = 0
    print("\n🛒 Your Cart:")
    print("-" * 40)
    for item in cart:
        print(f"- {item['name'].title()} | Brand: {item.get('brand','N/A').title()} | Price: Rs {item['price']}")
        total += item['price']
    print("-" * 40)
    print(f"💰 Total Price: Rs {total}")
    print("Type 'checkout' to complete your order.\n")

def checkout():
    global tracking_id
    if not cart:
        print("\n🛒 Your cart is empty. Please add items before checkout.\n")
        return
    
    tracking_id = random.randint(100000, 999999)
    print(f"\n✅ Your order has been placed successfully!")
    print(f"📦 Your tracking ID is: {tracking_id}\n")
    cart.clear()

def track_order():
    if tracking_id is None:
        print("\nBot: You have not placed any order yet.\n")
        return
    
    user_input = input("Bot: Please enter your 6-digit tracking ID: ").strip()
    if user_input == str(tracking_id):
        print("\nBot: ✅ Your parcel has been shipped and is on its way! 🚚\n")
    else:
        print("\nBot: ❌ Invalid tracking ID. Please check your number and try again.\n")

# --- MAIN LOOP ---
print("\n" + "="*50)
print("👟 WELCOME TO THE PAKISTAN SHOE STORE AI")
print("="*50)
print("Type 'exit' or 'quit' to close the app at any time.\n")

while True:
    raw_input = input("You: ").strip()
    if raw_input.lower() in ["exit", "quit"]:
        print("\nBot: Thank you for visiting! 😊\n")
        break

    # Clean the text before sending to the ML model
    cleaned_input = clean_text(raw_input)
    
    # Predict intent
    user_vector = vectorizer.transform([cleaned_input])
    tag = model.predict(user_vector)[0]

    # Route the intent to the correct function
    if tag == "greeting":
        print(f"\nBot: {get_response(tag)}\n")
    elif tag == "goodbye":
        print(f"\nBot: {get_response(tag)}\n")
        break
    elif tag == "product_search":
        print(f"\nBot: {get_response(tag)}")
        show_products(detect_product(raw_input), detect_brand(raw_input), detect_color(raw_input), detect_price_condition(raw_input), detect_stock(raw_input))
    elif tag == "add_to_cart":
        add_to_cart(raw_input)
    elif tag == "view_cart":
        view_cart()
    elif tag == "checkout":
        checkout()
    elif tag == "order_tracking":
        track_order()
    else:
        print("\nBot: Sorry, I didn't quite catch that. Could you rephrase?\n")
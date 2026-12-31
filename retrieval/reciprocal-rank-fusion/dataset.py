documents = {
    "D1": "Handmade wooden toy car for children",
    "D2": "Traditional wooden elephant toy handcrafted by artisans",
    "D3": "Colorful wooden toy train for kids",
    "D4": "Handwoven cotton saree with traditional patterns",
    "D5": "Pure silk saree handmade in Maharashtra",
    "D6": "Traditional cotton saree for daily wear",
    "D7": "Handmade clay pot for storing water",
    "D8": "Natural terracotta water pot made by artisans",
    "D9": "Decorative clay flower pot for garden",
    "D10": "Handcrafted wooden furniture for home decoration",
    "D11": "Organic cotton fabric for making clothes",
    "D12": "Handmade bamboo basket for storing fruits",
    "D13": "Traditional wooden spinning top toy",
    "D14": "Earthen clay vessel for cooling drinking water",
    "D15": "Handcrafted silver jewellery for women",
}

queries = {
    "Q1": "wooden toys for children",
    "Q2": "traditional cotton saree",
    "Q3": "clay pot for drinking water",
    "Q4": "handmade wooden toys",
    "Q5": "saree for women",
}

ground_truth = {
    "Q1": {"D1", "D2", "D3", "D13"},
    "Q2": {"D4", "D6"},
    "Q3": {"D7", "D8", "D14"},
    "Q4": {"D1", "D2", "D3", "D13"},
    "Q5": {"D4", "D5", "D6"},
}


if __name__ == "__main__":

    print("Total documents:", len(documents))
    print("Total queries:", len(queries))

    for qid, query in queries.items():
        print(f"\n{qid}: {query}")

        for doc_id in sorted(ground_truth[qid]):
            print(f"  {doc_id}: {documents[doc_id]}")
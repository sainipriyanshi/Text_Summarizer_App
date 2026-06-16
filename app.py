from fastapi import FastAPI, Request   # API endpoint or backend application with fastapi and requests for making HTTP requests or handling incoming requests

from pydantic import BaseModel
from pytest import Item # pydantic a python modue to validate requests
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re  # to clean the input text by removing special characters and extra spaces
from fastapi.templating import Jinja2Templates  # to render HTML templates for the frontend interface or to see UI with jinja2 templates

from fastapi.responses import HTMLResponse  # to return HTML responses for the frontend interface
from fastapi.staticfiles import StaticFiles  # to return static files or hndle html responses

# initializing the FastAPI application
app = FastAPI(title="Text Summarization APP", description="Text Summarization using T5 model", version="1.0")

# Load the T5 model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./manual_save")
tokenizer = T5Tokenizer.from_pretrained("./manual_save")

# device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

# templating , hmtl code as resopnse will go, where exists?
templates = Jinja2Templates(directory=".")

# Define input schema for dialogue => stirng format for dialogue
class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text = re.sub(r"\r\n", " ", text)  # for lines removal
    text = re.sub(r"\s+", " ", text)   # spaces
    text = re.sub(r"<.*?>", " ", text)   # html tags <p> <h1>
    text = text.strip().lower()                 # for removal of trailing space(starting and ending)
    return text

def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue)  # clean

    # tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt" # return pytorch tensors
    ).to(device)

    # generate the summary => token ids
    model.to(device)
    summary_id = model.generate(
        input_ids=inputs["input_ids"],  # two thing we got aftr tokenization => token ids and attention mask
        attention_mask=inputs["attention_mask"],
        max_length=150,  # 150 tokens atmax in summary
        num_beams=4, #beams algo in AI , here transformer generate 4 different sequences of output and give best one from them
        early_stopping=True
    )

    # token ids convert to text (summary) => decoding
    summary = tokenizer.decode(summary_id[0], skip_special_tokens=True) # EOS, SEP
    return summary


# API endpoints for summarization
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):  # async function to handle POST requests to the /summarize/ endpoint, where item is an instance of the DialogueInput class defined earlier, which will be automatically validated and parsed from the incoming request body. this function can process parallel with other reuests if it is incomplete or waiting for some response, it will not block the server and can handle other requests simultaneously.
     
     summary = summarize_dialogue(dialogue_input.dialogue)
     return {"summary": summary}

@app.get("/", response_class=HTMLResponse)  # send req. to html response
async def create_item(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})
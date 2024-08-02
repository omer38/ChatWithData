import os
from tqdm import tqdm
from typing import List
import math

folder = "MEB - data"

########### Functions to process MEB data and feed to Vespa ###########
def text_formatter(text: str) -> str:
    """
    Clean text from new lines and trailing spaces
    :param text: str: Text to clean
    :return: cleaned_text: str: Cleaned text
    """
    cleaned_text = text.replace("\n", " ").strip()
    return cleaned_text


def process_section(section_text: str) -> dict:
    """
    Process a section of the txt file
    :param section_text: str: Text of the section
    :return: section_dict: dict: Dictionary containing section topic, char_count, word_count and text
    """
    lines = section_text.split("\n")
    topic_line = lines[1].replace("#SECTION_TOPIC: ", "").replace("#", "").strip()
    text_lines = "\n".join(lines[2:-2]).replace("#SECTION_END#", "")
    text = text_formatter(topic_line + " " + text_lines)
    return {
        "section_topic": topic_line,
        "char_count": len(text),
        "word_count": len(text.split(" ")),
        "token_count": round(len(text)/4,0),
        "text": text
    }


def open_and_read_txt(file_path: str) -> List[dict]:
    """
    Open and read a txt file
    :param file_path: str: Path to the txt file
    :return: sections_and_texts: List of dictionaries containing section topic, char_count, word_count and text
    """
    sections_and_texts = []
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
        sections = content.split("#SECTION_START#")
        for section in tqdm(sections[1:]):
            sections_and_texts.append(process_section(section))
    return sections_and_texts

def divide_to_chunk_array(sections_and_texts: List[dict]) -> List[dict]:
    for part in sections_and_texts:
        if part["token_count"] < 500:
            chunk = [part["text"]]
            part["chunk"] = chunk
            part["number_of_chunks"] = len(chunk)
        else:
            num_chunks = math.ceil(part["token_count"] / 500)
            chunk_size = math.ceil(len(part["text"]) / num_chunks)
            chunk = [part["text"][i:i+chunk_size] for i in range(0, len(part["text"]), chunk_size)]
            part["chunk"] = chunk
            part["number_of_chunks"] = len(chunk)
    return sections_and_texts

def process_files_in_folder(folder_path: str) -> List[dict]:
    """
    Process all txt files in a folder
    :param folder_path: str: Path to the folder containing txt files
    :return: all_sections_and_texts: List of dictionaries containing section topic, char_count, word_count and text
    """
    all_sections_and_texts = []
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and file_path.endswith('.txt'):
            print(f"Processing file: {file_path}")
            sections_and_texts = open_and_read_txt(file_path)
            chunked_sections_and_texts = divide_to_chunk_array(sections_and_texts)
            all_sections_and_texts.extend(chunked_sections_and_texts)
    return all_sections_and_texts


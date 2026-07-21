import pdf from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import fs from "fs";
import dotenv from "dotenv";
import { Pinecone } from "@pinecone-database/pinecone";
dotenv.config();

// const dataBuffer = fs.readFileSync("story.pdf");

// Step1 - Vector Database
const pc = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY,
});
const index = pc.index("cohort-rag");

// const data = await pdf(dataBuffer);

// Step2 - Embedding Model
const embeddings = new MistralAIEmbeddings({
  apiKey: process.env.MISTRAL_API_KEY,
  model: "mistral-embed",
});

//Step3 - For Splitting Text
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 0,
});

//Step4 - Embedding for Query
const queryEmbedding = await embeddings.embedQuery(
  "How was the internship experience?",
);

// console.log(queryEmbedding);

//Step5 - Finding Result in PineCone Database
const results = await index.query({
  vector: queryEmbedding,
  topK: 2,
  includeMetadata: true,
});

//Step6 - Console the result in string format
console.log(JSON.stringify(results));

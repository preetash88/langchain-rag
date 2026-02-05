import "dotenv/config";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

const loader = new PDFLoader(
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nke-10k-2023.pdf",
);
const docs = await loader.load();
console.log(docs.length);
// console.log(docs[0].pageContent);

const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const splitDocs = await textSplitter.splitDocuments(docs);
console.log(splitDocs.length);
// console.log(splitDocs[0].pageContent);

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004",
});

const vectorStore = new MemoryVectorStore(embeddings);

await vectorStore.addDocuments(splitDocs);

const query = "What is the purpose of the NKE-10K form?";
// const results = await vectorStore.similaritySearch(query, 3);
// console.log(results.length);
// console.log(results);

const retriever = vectorStore.asRetriever({
  searchType: "mmr", //maximum marginal relevance(ignores duplicates among chunks)
  searchKwargs: {
    fetchK: 2,
  },
});

const results = await retriever._getRelevantDocuments(query);
console.log(results.length);
console.log(results);
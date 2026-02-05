import "dotenv/config";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings,
} from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { createAgent, dynamicSystemPromptMiddleware } from "langchain";

const basicModel = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 1024,
});

const pdfPaths = [
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nke-10k-2023.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\Nike-Inc-2025_10K.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nike-growth-story.pdf",
];

const allDocs = [];

for (const pdfpath of pdfPaths) {
  const loader = new PDFLoader(pdfpath);
  const docs = await loader.load();
  console.log(`Loaded ${docs.length} documents from ${pdfpath}`);
  allDocs.push(...docs);
}

const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});
const splitDocs = await textSplitter.splitDocuments(allDocs);
console.log(splitDocs.length);
// console.log(splitDocs[0].pageContent);

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004",
});

const vectorStore = new MemoryVectorStore(embeddings);

await vectorStore.addDocuments(splitDocs);

const ragMiddleware = dynamicSystemPromptMiddleware(async (state) => {
  const userMessage = state.messages[0].content;
  const contextMessage = typeof userMessage === "string" ? userMessage : "";
  const relevantDocs = await vectorStore.similaritySearch(contextMessage, 3);
  const docContent = relevantDocs.map((doc) => doc.pageContent).join("\n\n");

  return `You are a helpful assistant that answers questions based on the following retrieved documents:\n\n${docContent}\n\nUse only the above documents to answer the question. If you don't know the answer, say you don't know.`;
});

const ragAgent = createAgent({
  name: "RAGAgent",
  model: basicModel,
  tools: [],
  middleware: [ragMiddleware],
});

const response = await ragAgent.invoke({
  messages: [
    {
      role: "user",
      content:
        "What was Nike's revenue in 2023 & 2025 and from which town was it originated to grow into such a  giant?",
    },
  ],
});

console.log("Response:", response);

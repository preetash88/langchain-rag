import "dotenv/config";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings,
} from "@langchain/google-genai";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { createAgent, dynamicSystemPromptMiddleware, tool } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import z from "zod";

const basicModel = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0.1,
  apiKey: process.env.GOOGLE_API_KEY,
  maxOutputTokens: 1024,
});

const getWeather = tool(
  (input) => {
    return `Its sunny out in ${input.city}`;
  },
  {
    name: "GetWeather",
    description: "Gives the weather details of a specified city.",
    schema: z.object({
      city: z.string().describe("The city to get the weather for"),
    }),
  },
);

const pdfPaths = [
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nke-10k-2023.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\Nike-Inc-2025_10K.pdf",
  "C:\\Users\\mmyst\\OneDrive\\Desktop\\all\\ProjectDocs\\ProjectDocs\\nike-growth-story.pdf",
];

const allDocs = [];

for (const pdfPath of pdfPaths) {
  const loader = new PDFLoader(pdfPath);
  const docs = await loader.load();
  allDocs.push(...docs);
}

const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});

const allSplits = await textSplitter.splitDocuments(allDocs);
console.log(allSplits.length);

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004",
});

const vectorStore = new MemoryVectorStore(embeddings);
await vectorStore.addDocuments(allSplits);

const retrieve = tool(
  async ({ query }) => {
    const retrievedDocs = await vectorStore.similaritySearch(query, 2);
    const docsContent = retrievedDocs
      .map((doc) => doc.pageContent)
      .join("\n\n");
    return docsContent;
  },
  {
    name: "retrieve",
    description: "Retrieve information from multiple pdf documents",
    schema: z.object({
      query: z.string(),
    }),
  },
);

const emailTool = tool(
  ({ recipient, subject }) => {
    `Email sent to ${recipient} with subject ${subject}`;
  },
  {
    name: "send_email",
    description: "send an email to some one",
    schema: z.object({
      recipient: z.string(),
      subject: z.string(),
    }),
  },
);

const checkpointer = new MemorySaver();

const agent = createAgent({
  model: basicModel,
  tools: [retrieve, getWeather, emailTool],
  systemPrompt:
    "You have access to a tools that retrieves context from multiple PDF documents & get weather & email, use the tool to help answer user queries",
  checkpointer,
});

export const graph = agent;

await graph.invoke(
  {
    messages: [
      {
        role: "user",
        content: "What does the Nike 2023 10K say about revenue growth?",
      },
    ],
  },
  {
    configurable: {
      thread_id: "my-thread-id",
    },
  },
);

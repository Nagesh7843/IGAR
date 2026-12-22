import { atomWithKVStorage } from "./atoms/atomWithKVStorage";

export type IgarViewMode = "client" | "reliability";

export const igarViewModeAtom = atomWithKVStorage<IgarViewMode>("igar_view_mode", "client");
export const igarBackendUrlAtom = atomWithKVStorage<string>(
  "igar_backend_url",
  "http://127.0.0.1:8000",
);

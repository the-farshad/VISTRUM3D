import { useEffect, useRef } from "react";
import { EditorView, basicSetup } from "codemirror";
import { keymap } from "@codemirror/view";
import { StreamLanguage } from "@codemirror/language";
import { toml } from "@codemirror/legacy-modes/mode/toml";
import { oneDark } from "@codemirror/theme-one-dark";

interface Props {
  path: string;
  text: string;
  /** The text after each change. */
  onChange: (text: string) => void;
  onSave: (text: string) => void;
}

/** Model file editor with TOML highlighting; Ctrl+S saves. */
export default function Editor({ path, text, onChange, onSave }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const save = useRef(onSave);
  save.current = onSave;
  const changed = useRef(onChange);
  changed.current = onChange;
  const initial = useRef(text);
  initial.current = text;

  useEffect(() => {
    const v = new EditorView({
      doc: initial.current,
      parent: host.current!,
      extensions: [
        basicSetup,
        StreamLanguage.define(toml),
        oneDark,
        EditorView.theme({ "&": { height: "100%" }, ".cm-scroller": { fontFamily: "var(--mono)" } }),
        keymap.of([
          {
            key: "Mod-s",
            preventDefault: true,
            run: (ed) => {
              save.current(ed.state.doc.toString());
              return true;
            },
          },
        ]),
        EditorView.updateListener.of((u) => {
          if (u.docChanged) changed.current(u.state.doc.toString());
        }),
      ],
    });
    view.current = v;
    return () => v.destroy();
    // Recreate the editor when another file is opened (it starts from the
    // current text, which changes only through it while it is shown).
  }, [path]);

  return (
    <div className="editor">
      <div className="editor-bar">
        <span className="mono">{path}</span>
        <button onClick={() => view.current && onSave(view.current.state.doc.toString())}>Save (Ctrl+S)</button>
      </div>
      <div className="editor-host" ref={host} />
    </div>
  );
}

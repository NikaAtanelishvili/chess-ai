/** The parts of cm-chessboard (plain JavaScript) that the app uses. */
declare module "cm-chessboard" {
  export const COLOR: { white: "w"; black: "b" };
  export const FEN: { start: string; empty: string };
  export const BORDER_TYPE: { none: "none"; thin: "thin"; frame: "frame" };
  export const INPUT_EVENT_TYPE: {
    moveInputStarted: "moveInputStarted";
    movingOverSquare: "movingOverSquare";
    validateMoveInput: "validateMoveInput";
    moveInputCanceled: "moveInputCanceled";
    moveInputFinished: "moveInputFinished";
  };
  export interface MoveInputEvent {
    chessboard: Chessboard;
    type: string;
    squareFrom: string;
    squareTo?: string;
    piece?: string;
    legalMove?: boolean;
  }
  export interface ChessboardProps {
    position?: string;
    orientation?: "w" | "b";
    responsive?: boolean;
    assetsUrl?: string;
    style?: {
      cssClass?: string;
      showCoordinates?: boolean;
      borderType?: string;
      pieces?: { file?: string };
      animationDuration?: number;
    };
    extensions?: { class: unknown; props?: Record<string, unknown> }[];
  }
  export class Chessboard {
    constructor(context: HTMLElement, props?: ChessboardProps);
    state: { moveInputProcess: Promise<unknown> };
    setPosition(fen: string, animated?: boolean): Promise<void>;
    setOrientation(color: "w" | "b", animated?: boolean): Promise<void>;
    getOrientation(): "w" | "b";
    enableMoveInput(handler: (event: MoveInputEvent) => boolean | undefined, color?: "w" | "b"): void;
    disableMoveInput(): void;
    isMoveInputEnabled(): boolean;
    // Markers
    addMarker(type: unknown, square: string): void;
    removeMarkers(type?: unknown, square?: string): void;
    addLegalMovesMarkers(moves: { to: string; promotion?: string }[]): void;
    removeLegalMovesMarkers(): void;
    // Arrows
    addArrow(type: unknown, from: string, to: string): void;
    removeArrows(type?: unknown, from?: string, to?: string): void;
    // Promotion dialog
    showPromotionDialog(
      square: string,
      color: "w" | "b",
      callback: (result: { type: "pieceSelected" | "canceled"; piece?: string }) => void,
    ): void;
    destroy(): void;
  }
}
declare module "cm-chessboard/src/extensions/markers/Markers.js" {
  export const MARKER_TYPE: Record<"frame" | "square" | "dot" | "bevel" | "circle", unknown>;
  export class Markers {}
}
declare module "cm-chessboard/src/extensions/promotion-dialog/PromotionDialog.js" {
  export class PromotionDialog {}
}
declare module "cm-chessboard/src/extensions/accessibility/Accessibility.js" {
  export class Accessibility {}
}
declare module "cm-chessboard/src/extensions/arrows/Arrows.js" {
  export class Arrows {}
}

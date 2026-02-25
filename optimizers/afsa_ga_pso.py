# source oace/bin/activate
# python3 -X utf8 -u -m optimizers.afsa_ga_pso 2>&1 | tee teste5.log
import numpy as np
from optimizers.afsa import AFSA
from optimizers.pso import PSO
from models.architecture_loader import archictectures
from utils.oace_evaluation import calculate_oace_score
from typing import Dict, Any, Tuple, List, Type
from pydantic import BaseModel
import torch
from tqdm import tqdm
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import get_cifar10_dataloaders
from utils.optimization_logger import OptimizationLogger
import time

class AFSAPSO:
    """
    Implementa o algoritmo híbrido AFSA-PSO para otimização de arquiteturas
    de redes neurais profundas usando o score OACE como função de fitness.

    Fluxo:
        1. AFSA gera uma população inicial diversificada (baseada em diversidade estrutural).
        2. PSO recebe essa população e otimiza utilizando o score OACE como aptidão.
        3. A melhor solução encontrada pelo PSO é retornada como resultado final.
    """

    def __init__(
        self,
        population_size: int,
        max_iter: int,
        train_loader,
        val_loader,
        test_loader,
        classes: List[str],
        lambda_param: float = 0.5,
        afsa_params: Dict[str, Any] = None,
        pso_params: Dict[str, Any] = None,
        architectures_to_optimize: List[str] = None,
        log_dir: str = "results"
    ):
        """
        Inicializa o otimizador AFSA-PSO.

        Args:
            population_size (int): Tamanho da população para cada algoritmo.
            max_iter (int): Número máximo de iterações do PSO.
            train_loader: DataLoader para treinamento.
            val_loader: DataLoader para validação.
            test_loader: DataLoader para teste.
            classes (List[str]): Lista de classes do problema.
            lambda_param (float): Parâmetro de trade-off λ do OACE (entre 0 e 1).
            afsa_params (dict): Parâmetros para o AFSA.
            pso_params (dict): Parâmetros para o PSO.
            architectures_to_optimize (List[str]): Arquiteturas a otimizar. Se None, usa todas.
            log_dir (str): Diretório para salvar os logs da otimização.
        """
        # Arquiteturas disponíveis para otimização
        if architectures_to_optimize is None:
            self.architectures_to_optimize = list(archictectures.keys())
        else:
            self.architectures_to_optimize = architectures_to_optimize

        print(f"📋 Arquiteturas para otimização: {self.architectures_to_optimize}")

        self.all_architectures = {
            name: archictectures[name] for name in self.architectures_to_optimize
        }
        self.population_size = population_size
        self.max_iter = max_iter
        self.lambda_param = lambda_param

        # DataLoaders e classes
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.classes = classes

        # Define os limites do espaço de busca considerando todas as arquiteturas
        self.param_bounds = self._get_unified_param_bounds()
        # +1 dimensão para escolha da arquitetura (architecture_index)
        self.n_dim = len(self.param_bounds) + 1

        print(f"🎯 Dimensões do espaço de busca: {self.n_dim}")
        print(f"📏 Limites dos parâmetros: {self.param_bounds}")

        # Parâmetros padrão para o AFSA
        if afsa_params is None:
            afsa_params = {"visual": 0.5, "step": 0.1, "try_times": 5, "max_iter": 50}
        self.afsa_params = afsa_params

        # Parâmetros padrão para o PSO
        if pso_params is None:
            pso_params = {
                "c1": 1.5,
                "c2": 1.5,
                "w": 0.7,
                "k": 3,
                "p": 2
            }
        self.pso_params = pso_params

        # Componentes do algoritmo
        self.afsa = None
        self.pso = None
        self.best_solution = None
        self.best_fitness = float("-inf")  # OACE é maximizado
        self.history = []

        # Métricas e limites
        self.metrics_history = []
        self.metrics_ranges = None

        # Cache para evitar re-avaliação de candidatos idênticos
        self.candidates_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        # Logger
        self.logger = OptimizationLogger(log_dir=log_dir)

        experiment_config = {
            "population_size": population_size,
            "max_iter": max_iter,
            "lambda_param": lambda_param,
            "afsa_params": afsa_params,
            "pso_params": pso_params,
            "architectures_to_optimize": architectures_to_optimize
        }
        self.logger.start_experiment(experiment_config)

    # ------------------------------------------------------------------
    # Espaço de busca
    # ------------------------------------------------------------------

    def _get_unified_param_bounds(self) -> Dict[str, Tuple[float, float]]:
        """
        Define os limites unificados do espaço de busca para todos os parâmetros
        de todas as arquiteturas disponíveis.
        """
        bounds = {}
        all_param_names = set()

        for arch_name, arch_info in self.all_architectures.items():
            params_class = type(arch_info["params"])
            for field_name in params_class.model_fields.keys():
                if field_name not in [
                    "num_classes",
                    "weight_init_fn",
                    "batch_norm",
                    "randomize",
                ]:
                    all_param_names.add(field_name)

        for param_name in all_param_names:
            if param_name == "dropout_rate":
                bounds[param_name] = (0.0, 0.5)
            elif param_name == "min_channels":
                bounds[param_name] = (8, 64)
            elif param_name == "max_channels":
                bounds[param_name] = (128, 2048)
            elif param_name == "num_layers":
                bounds[param_name] = (2, 20)
            elif param_name == "width_multiplier":
                bounds[param_name] = (0.5, 1.5)
            elif param_name == "resolution_multiplier":
                bounds[param_name] = (0.5, 1.0)
            else:
                bounds[param_name] = (0.0, 1.0)

        return bounds

    # ------------------------------------------------------------------
    # Conversão vetor → arquitetura
    # ------------------------------------------------------------------

    def _get_architecture_from_vector(self, x: np.ndarray) -> Tuple[str, Dict[str, Any]]:
        """
        Extrai a arquitetura escolhida e seus parâmetros do vetor de otimização.

        Args:
            x (np.ndarray): Vetor [architecture_index_normalizado, param1, param2, ...]

        Returns:
            Tuple[str, Dict[str, Any]]: (nome_da_arquitetura, parâmetros)
        """
        architecture_index_normalized = x[0]
        n_architectures = len(self.architectures_to_optimize)
        architecture_index = int(architecture_index_normalized * n_architectures)
        architecture_index = max(0, min(architecture_index, n_architectures - 1))
        architecture_name = self.architectures_to_optimize[architecture_index]
        params_vector = x[1:]
        architecture_params = self._convert_params_for_architecture(params_vector, architecture_name)
        return architecture_name, architecture_params

    def _convert_params_for_architecture(
        self, params_vector: np.ndarray, architecture_name: str
    ) -> Dict[str, Any]:
        """
        Converte um vetor de parâmetros normalizados para os parâmetros
        específicos de uma arquitetura.
        """
        architecture_info = self.all_architectures[architecture_name]
        params_class = type(architecture_info["params"])
        params = {}

        param_index = 0
        for param_name, (min_val, max_val) in self.param_bounds.items():
            if param_name in params_class.model_fields:
                normalized_value = params_vector[param_index] * (max_val - min_val) + min_val
                field = params_class.model_fields[param_name]
                field_type = field.annotation

                if field_type == int:
                    params[param_name] = int(round(normalized_value))
                elif field_type == float:
                    params[param_name] = float(normalized_value)
                elif field_type == bool:
                    params[param_name] = bool(round(normalized_value))
                else:
                    params[param_name] = normalized_value

            param_index += 1

        params["num_classes"] = len(self.classes)

        if "batch_norm" in params_class.model_fields:
            params["batch_norm"] = True

        return params

    def _convert_to_architecture_params(self, x: np.ndarray) -> Tuple[str, Dict[str, Any]]:
        """Alias conveniente para `_get_architecture_from_vector`."""
        return self._get_architecture_from_vector(x)

    # ------------------------------------------------------------------
    # Geração de candidatos iniciais (AFSA)
    # ------------------------------------------------------------------

    def _generate_initial_candidates(
        self,
    ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, Dict[str, float]]]]:
        """
        Gera candidatos iniciais usando AFSA para diversificar os movimentos
        do enxame de partículas.

        O AFSA explora o espaço de busca de forma inteligente usando comportamentos
        de peixes artificiais (cluster, forrageamento, movimento aleatório) para
        criar uma população inicial diversificada que será usada pelo PSO.

        Returns:
            Tuple: (candidatos, lista de tuplas (candidato, métricas))
        """
        afsa = AFSA(
            population_size=self.population_size,
            n_dim=self.n_dim,
            visual=0.5,
            step=0.1,
            try_times=5,
            max_iter=50,
            lower_bound=0.0,
            upper_bound=1.0,
        )

        def afsa_fitness(x):
            """Função de diversidade usada internamente pelo AFSA."""
            _, _ = self._convert_to_architecture_params(x)
            diversity_score = 0

            # Incentiva diversidade na escolha da arquitetura
            diversity_score += abs(x[0] - 0.5) * 2

            param_vector = x[1:]
            for i, (param_name, (min_val, max_val)) in enumerate(self.param_bounds.items()):
                if i < len(param_vector):
                    normalized_value = param_vector[i]
                    edge_bonus = min(normalized_value, 1 - normalized_value) * 2
                    diversity_score += (1 - edge_bonus)

                    if param_name in ["min_channels", "max_channels", "num_layers"]:
                        diversity_score += abs(normalized_value - 0.5) * 2
                    elif param_name == "dropout_rate":
                        diversity_score += (1 - normalized_value) * 0.5

            # Penaliza soluções muito similares
            similarity_penalty = 0
            if hasattr(afsa, "population") and len(afsa.population) > 1:
                for other_x in afsa.population:
                    if not np.array_equal(x, other_x):
                        distance = np.linalg.norm(x - other_x)
                        if distance < 0.3:
                            similarity_penalty += (0.3 - distance) * 5

            return diversity_score - similarity_penalty

        print(f"\n🐟 Configurando função de fitness do AFSA (baseada em diversidade)")
        afsa.fitness_function = afsa_fitness

        print(f"\n🐟 Executando AFSA por {self.afsa_params['max_iter']} iterações...")
        candidates = afsa.optimize()

        print(f"\n✅ AFSA concluído!")
        print(f"   • {len(candidates)} candidatos gerados com diversidade de arquiteturas")
        architectures_used = set()
        for candidate in candidates:
            arch_name, _ = self._convert_to_architecture_params(candidate)
            architectures_used.add(arch_name)
        print(f"   • Arquiteturas exploradas: {list(architectures_used)}")
        print(f"   • Parâmetros otimizados: {len(self.param_bounds)} parâmetros")

        # Warm-up dos candidatos para obter métricas
        print(f"\n🔥 WARM-UP: Treinando e avaliando candidatos AFSA")
        print("-" * 50)
        candidates_metrics = []
        for candidate in tqdm(candidates, desc="Warm-up"):
            metrics = self._warm_up_candidate(candidate)
            candidates_metrics.append((candidate, metrics))

        return candidates, candidates_metrics

    # ------------------------------------------------------------------
    # Avaliação de candidatos
    # ------------------------------------------------------------------

    def _warm_up_candidate(self, candidate_vector: np.ndarray) -> Dict[str, float]:
        """
        Treina e avalia um candidato, retornando suas métricas.
        Utiliza cache para evitar re-avaliação de candidatos idênticos.

        Args:
            candidate_vector (np.ndarray): Vetor completo do candidato.

        Returns:
            Dict[str, float]: Métricas do candidato após o warm-up.
        """
        candidate_key = tuple(np.round(candidate_vector, decimals=4))

        if candidate_key in self.candidates_cache:
            self.cache_hits += 1
            print(f"🎯 Cache HIT! Candidato já avaliado (total hits: {self.cache_hits})")
            return self.candidates_cache[candidate_key]

        self.cache_misses += 1

        architecture_name, architecture_params = self._convert_to_architecture_params(candidate_vector)

        print(f"   🏗️  Arquitetura: {architecture_name}")
        print(f"   ⚙️  Parâmetros: {architecture_params}")

        architecture_info = self.all_architectures[architecture_name]
        params_class = type(architecture_info["params"])
        params = params_class(**architecture_params)

        test_metrics = architecture_info["warm_up"](
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            test_loader=self.test_loader,
            classes=self.classes,
            num_epochs=1,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            params=params,
        )

        self.candidates_cache[candidate_key] = test_metrics
        print(test_metrics)
        print(f"💾 Resultado salvo no cache. Total cached: {len(self.candidates_cache)}")

        return test_metrics

    def _calculate_metrics_ranges(
        self, candidates_metrics: List[Tuple[np.ndarray, Dict[str, float]]]
    ) -> None:
        """
        Calcula os limites (min/max) para cada métrica.

        Args:
            candidates_metrics: Lista de tuplas (candidato, métricas).
        """
        print("Calculando limites das métricas...")

        all_metrics = [metrics for _, metrics in candidates_metrics]
        self.metrics_history.extend(candidates_metrics)

        assertiveness_ranges = {
            "top1_acc": {
                "min": min(m["top1_acc"] for m in all_metrics),
                "max": max(m["top1_acc"] for m in all_metrics),
            },
            "top5_acc": {
                "min": min(m["top5_acc"] for m in all_metrics),
                "max": max(m["top5_acc"] for m in all_metrics),
            },
            "precision_macro": {
                "min": min(m["precision_macro"] for m in all_metrics),
                "max": max(m["precision_macro"] for m in all_metrics),
            },
            "recall_macro": {
                "min": min(m["recall_macro"] for m in all_metrics),
                "max": max(m["recall_macro"] for m in all_metrics),
            },
            "f1_macro": {
                "min": min(m["f1_macro"] for m in all_metrics),
                "max": max(m["f1_macro"] for m in all_metrics),
            },
        }

        cost_ranges = {
            "total_params": {
                "min": min(m["total_params"] for m in all_metrics),
                "max": max(m["total_params"] for m in all_metrics),
            },
            "avg_inference_time": {
                "min": min(m["avg_inference_time"] for m in all_metrics),
                "max": max(m["avg_inference_time"] for m in all_metrics),
            },
            "memory_used_mb": {
                "min": min(m["memory_used_mb"] for m in all_metrics),
                "max": max(m["memory_used_mb"] for m in all_metrics),
            },
            "gflops": {
                "min": min(m["gflops"] for m in all_metrics),
                "max": max(m["gflops"] for m in all_metrics),
            },
        }

        self.metrics_ranges = {
            "assertiveness": assertiveness_ranges,
            "cost": cost_ranges,
        }

    def fitness_function(self, x: np.ndarray) -> float:
        """
        Função de fitness: avalia um candidato usando o score OACE.

        Args:
            x (np.ndarray): Vetor de parâmetros normalizados.

        Returns:
            float: Score OACE (entre 0 e 1).
        """
        cache_key = str(x.tolist())

        if cache_key in self.candidates_cache:
            self.cache_hits += 1
            print(f"🎯 Cache HIT! Candidato já avaliado (total hits: {self.cache_hits})")
            return self.candidates_cache[cache_key]

        self.cache_misses += 1
        print(f"🆕 Novo candidato avaliado - Score OACE: ", end="")

        metrics = self._warm_up_candidate(x)
        score = self._calculate_oace_score(metrics)

        self.candidates_cache[cache_key] = score
        print(f"{score:.6f}")

        if score > 1.0:
            print(f"⚠️  AVISO: Score OACE inválido ({score:.6f}) > 1.0. Corrigindo...")
            score = 1.0
        elif score < 0.0:
            print(f"⚠️  AVISO: Score OACE inválido ({score:.6f}) < 0.0. Corrigindo...")
            score = 0.0

        return score

    # ------------------------------------------------------------------
    # Inicialização dos componentes
    # ------------------------------------------------------------------

    def initialize_components(self):
        """Inicializa os componentes AFSA e PSO do algoritmo."""
        self.afsa = AFSA(
            population_size=self.population_size,
            n_dim=self.n_dim,
            visual=self.afsa_params["visual"],
            step=self.afsa_params["step"],
            try_times=self.afsa_params["try_times"],
            max_iter=self.afsa_params["max_iter"],
            lower_bound=0.0,
            upper_bound=1.0,
        )

        self.pso = PSO(
            population_size=self.population_size,
            n_dim=self.n_dim,
            max_iter=self.max_iter,
            lower_bound=0.0,
            upper_bound=1.0,
            afsa_params=self.afsa_params,
            pso_options=self.pso_params,
            logger=self.logger
        )

    # ------------------------------------------------------------------
    # Pipeline principal
    # ------------------------------------------------------------------

    def optimize(self):
        """
        Executa o processo de otimização AFSA-PSO:

        Fase 1 (AFSA): Geração de população inicial diversificada.
        Fase 2 (PSO):  Otimização com score OACE como função de aptidão.

        Returns:
            tuple: (nome_da_melhor_arquitetura, parâmetros, melhor_score_oace)
        """
        print("=" * 60)
        print("INICIANDO OTIMIZAÇÃO AFSA-PSO")
        print("=" * 60)

        try:
            self.initialize_components()

            config = {
                "population_size": self.population_size,
                "max_iter": self.max_iter,
                "lambda_param": self.lambda_param,
                "afsa_params": self.afsa_params,
                "pso_params": self.pso_params,
                "architectures_to_optimize": self.architectures_to_optimize
            }
            self.logger.start_experiment(config)

            # --- FASE 1: AFSA ---
            print("\n" + "=" * 50)
            print("FASE 1: GERAÇÃO DE POPULAÇÃO COM AFSA")
            print("=" * 50)

            print("\n→ Gerando população inicial diversificada com AFSA...")
            initial_population, candidates_metrics = self._generate_initial_candidates()

            print("initial_population: ", initial_population)
            print("candidates_metrics: ", candidates_metrics)

            self._calculate_metrics_ranges(candidates_metrics)

            # --- FASE 2: PSO com população do AFSA ---
            print("\n" + "=" * 50)
            print("FASE 2: OTIMIZAÇÃO COM PSO")
            print("=" * 50)

            print("\n→ Executando PSO com população inicial diversificada do AFSA...")
            best_position, best_fitness = self._execute_afsa_pso_phase(
                initial_population, candidates_metrics
            )

            print("\nbest_position: ", best_position)
            print("best_fitness: ", best_fitness)

            # --- Resultado final ---
            self.best_solution = best_position
            self.best_fitness = best_fitness

            best_architecture_name, best_architecture_params = (
                self._convert_to_architecture_params(best_position)
            )

            final_metrics = self._warm_up_candidate(best_position)
            print(f"\nfinal_metrics da melhor solução: {final_metrics}\n")

            print("\n" + "=" * 60)
            print("🎉 OTIMIZAÇÃO AFSA-PSO CONCLUÍDA")
            print("=" * 60)
            print(f"🏆 RESULTADO FINAL:")
            print(f"   • Melhor arquitetura: {best_architecture_name}")
            print(f"   • Score OACE final:   {best_fitness:.6f}")
            print(f"   • Parâmetros da melhor arquitetura:")
            for key, value in best_architecture_params.items():
                print(f"     - {key}: {value}")

            print(f"\n📊 MÉTRICAS FINAIS DA MELHOR ARQUITETURA:")
            print(f"   • Top-1 Accuracy:   {final_metrics['top1_acc']:.4f}")
            print(f"   • Top-5 Accuracy:   {final_metrics['top5_acc']:.4f}")
            print(f"   • Precision Macro:  {final_metrics['precision_macro']:.4f}")
            print(f"   • Recall Macro:     {final_metrics['recall_macro']:.4f}")
            print(f"   • F1 Macro:         {final_metrics['f1_macro']:.4f}")
            print(f"   • Total Parâmetros: {final_metrics['total_params']:,}")
            print(f"   • Tempo Inferência: {final_metrics['avg_inference_time']:.4f}s")
            print(f"   • Memória:          {final_metrics['memory_used_mb']:.2f} MB")
            print(f"   • GFLOPs:           {final_metrics['gflops']:.2f}")

            total_evaluations = self.cache_hits + self.cache_misses
            cache_efficiency = (self.cache_hits / total_evaluations * 100) if total_evaluations > 0 else 0
            print(f"\n📊 Estatísticas de Cache:")
            print(f"   Total de avaliações:           {total_evaluations}")
            print(f"   Cache hits:                    {self.cache_hits} ({cache_efficiency:.1f}%)")
            print(f"   Cache misses:                  {self.cache_misses}")
            print(f"   Candidatos únicos avaliados:   {len(self.candidates_cache)}")

            self.logger.log_final_results(
                best_architecture=best_architecture_name,
                best_params=best_architecture_params,
                best_fitness=best_fitness,
                final_metrics=final_metrics
            )

            return best_architecture_name, best_architecture_params, best_fitness

        except Exception as e:
            print(f"\n❌ Erro durante a otimização: {str(e)}")
            if hasattr(self, 'logger'):
                try:
                    self.logger._save_log()
                    print(f"\n✓ Logs parciais salvos em: {self.logger.log_dir}/{self.logger.current_experiment}")
                except Exception:
                    pass
            raise

    # ------------------------------------------------------------------
    # Fase PSO
    # ------------------------------------------------------------------

    def _execute_afsa_pso_phase(self, initial_population, candidates_metrics):
        """
        Executa o PSO usando a população gerada pelo AFSA como ponto de partida.

        Args:
            initial_population (np.ndarray): Candidatos gerados pelo AFSA.
            candidates_metrics (list): Lista de (candidato, métricas) do warm-up AFSA.

        Returns:
            Tuple[np.ndarray, float]: (melhor_posição, melhor_fitness_oace)
        """
        print("\nPSO: Inicializando com soluções do AFSA...")
        print("  • Calculando score OACE dos candidatos iniciais...")

        initial_fitness = []
        for candidate, metrics in candidates_metrics:
            print(f"\nAvaliando candidato {candidate} com OACE\n")
            score = self._calculate_oace_score(metrics)
            initial_fitness.append(score)

        initial_fitness = np.array(initial_fitness)
        print("\ninitial_fitness AFSA → PSO: ", initial_fitness)

        best_idx = np.argmax(initial_fitness)
        print("\nMelhor candidato AFSA (best_idx): ", best_idx)

        self.logger.log_iteration(
            iteration=0,
            phase="AFSA-PSO",
            population=initial_population,
            fitness_values=initial_fitness,
            best_position=initial_population[best_idx],
            best_fitness=initial_fitness[best_idx],
            metrics=candidates_metrics[best_idx][1],
            oace_score=initial_fitness[best_idx]
        )

        def pso_fitness_function(x):
            # PSO minimiza, então negamos o OACE (que é maximizado)
            if x.ndim == 1:
                return -self.fitness_function(x)
            else:
                return -np.array([self.fitness_function(xi) for xi in x])

        self.pso.fitness_function = pso_fitness_function

        print("  • Inicializando enxame PSO com população do AFSA...")
        self.pso.initialize_swarm_with_population(initial_population)

        print("  • PSO explorando espaço de busca...")
        best_pos, best_cost = self.pso.optimize(metrics_function=self._warm_up_candidate)

        print("\nbest_pos PSO: ", best_pos)
        print("\nbest_cost PSO (interno, minimização): ", best_cost)
        try:
            print(f"best_score PSO (OACE, maximização): {-float(best_cost):.6f}")
        except Exception:
            pass

        final_population = self.pso.optimizer.swarm.position
        print("final_population PSO: ", final_population)

        # Garante que best_pos também seja incluído na avaliação final
        all_candidates = np.vstack([final_population, best_pos.reshape(1, -1)])
        print(f"  • Avaliando {len(all_candidates)} soluções finais do PSO (incluindo best_pos)...")

        final_fitness = np.array([self.fitness_function(pos) for pos in all_candidates])

        best_final_idx = np.argmax(final_fitness)
        best_position = all_candidates[best_final_idx]
        best_fitness = final_fitness[best_final_idx]

        print(f"\n  • Melhor score OACE (PSO): {best_fitness:.6f}")
        print(f"  • Best_pos incluído: {best_pos.tolist()}")

        # Log da iteração final
        best_metrics = self._warm_up_candidate(best_position)
        self.logger.log_iteration(
            iteration=self.max_iter,
            phase="PSO",
            population=final_population,
            fitness_values=final_fitness[:-1],  # exclui o best_pos adicionado
            best_position=best_position,
            best_fitness=best_fitness,
            metrics=best_metrics,
            oace_score=best_fitness
        )

        return best_position, best_fitness

    # ------------------------------------------------------------------
    # Score OACE
    # ------------------------------------------------------------------

    def _calculate_oace_score(self, metrics: Dict[str, float]) -> float:
        """
        Calcula o score OACE para um conjunto de métricas.

        Args:
            metrics (dict): Métricas do candidato.

        Returns:
            float: Score OACE (entre 0 e 1).
        """
        print(f"   📊 Calculando score OACE...")

        assertiveness_weights = {
            "top1_acc":        0.40,
            "top5_acc":        0.15,
            "precision_macro": 0.25,
            "recall_macro":    0.15,
            "f1_macro":        0.05,
        }
        cost_weights = {
            "total_params":       0.25,
            "avg_inference_time": 0.25,
            "memory_used_mb":     0.25,
            "gflops":             0.25,
        }

        self._update_metrics_ranges(metrics)

        print(f"      • Limites assertividade: {self.metrics_ranges['assertiveness']}")
        print(f"      • Limites custo:         {self.metrics_ranges['cost']}")
        print(f"      • Lambda (trade-off):    {self.lambda_param}")

        score = calculate_oace_score(
            assertiveness_metrics={
                "top1_acc":        metrics["top1_acc"],
                "top5_acc":        metrics["top5_acc"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro":    metrics["recall_macro"],
                "f1_macro":        metrics["f1_macro"],
            },
            cost_metrics={
                "total_params":       metrics["total_params"],
                "avg_inference_time": metrics["avg_inference_time"],
                "memory_used_mb":     metrics["memory_used_mb"],
                "gflops":             metrics["gflops"],
            },
            lambda_param=self.lambda_param,
            assertiveness_weights=assertiveness_weights,
            cost_weights=cost_weights,
            assertiveness_min_max=self.metrics_ranges["assertiveness"],
            cost_min_max=self.metrics_ranges["cost"],
        )

        print(f"      • Score OACE calculado: {score:.6f}")

        if not (0.0 <= score <= 1.0):
            print(f"⚠️  AVISO: Score fora do range [0,1]: {score:.6f}")
            score = max(0.0, min(1.0, score))
            print(f"   Score corrigido: {score:.6f}")

        return score

    def _update_metrics_ranges(self, new_metrics: Dict[str, float]) -> None:
        """
        Atualiza os limites min/max das métricas dinamicamente.

        Args:
            new_metrics (dict): Novas métricas a serem incluídas nos limites.
        """
        if self.metrics_ranges is None:
            return

        for metric in ["top1_acc", "top5_acc", "precision_macro", "recall_macro", "f1_macro"]:
            if metric in new_metrics and metric in self.metrics_ranges["assertiveness"]:
                v = new_metrics[metric]
                self.metrics_ranges["assertiveness"][metric]["min"] = min(
                    self.metrics_ranges["assertiveness"][metric]["min"], v
                )
                self.metrics_ranges["assertiveness"][metric]["max"] = max(
                    self.metrics_ranges["assertiveness"][metric]["max"], v
                )

        for metric in ["total_params", "avg_inference_time", "memory_used_mb", "gflops"]:
            if metric in new_metrics and metric in self.metrics_ranges["cost"]:
                v = new_metrics[metric]
                self.metrics_ranges["cost"][metric]["min"] = min(
                    self.metrics_ranges["cost"][metric]["min"], v
                )
                self.metrics_ranges["cost"][metric]["max"] = max(
                    self.metrics_ranges["cost"][metric]["max"], v
                )
